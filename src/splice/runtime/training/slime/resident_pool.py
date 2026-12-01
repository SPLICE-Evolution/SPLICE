"""Shared inference replicas, with optional GPU lending to a persistent trainer."""

from contextlib import contextmanager

from .engine_pool import SGLangEnginePool


class ResidentSGLangEnginePool(SGLangEnginePool):
    def __init__(self, *args, shared_engine_count=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.policy_version = None
        self._foreground_waiting = 0
        self._disabled = set()
        self.shared_engine_count = shared_engine_count

    @contextmanager
    def training(self, engine_count):
        """Drain only the shared GPUs; other replicas keep serving drafts."""
        indices = set(range(engine_count))
        with self._capacity:
            self._capacity.wait_for(lambda: not self._changing)
            self._disabled.update(indices)
            self._capacity.wait_for(lambda: not any(self._active[i] for i in indices))
        yield
        # Reopen only after successful memory restoration/publication. On an
        # exception these GPUs remain unavailable until the session is closed.
        with self._capacity:
            self._disabled.difference_update(indices)
            self._capacity.notify_all()

    @contextmanager
    def _boundary(self):
        with self._capacity:
            self._capacity.wait_for(lambda: not self._changing)
            self._changing = True
            self._capacity.wait_for(lambda: not any(self._active))
        try:
            yield
        finally:
            with self._capacity:
                self._changing = False
                self._capacity.notify_all()

    @contextmanager
    def publication(self, version):
        with self._boundary():
            yield
            self.policy_version = version
            self._ready = True

    def activate(self, checkpoint):
        with self.publication(checkpoint.policy_version):
            self._all(lambda engine: engine.activate(checkpoint))

    def _request(self, route):
        if route != "get_weight_version":
            raise ValueError(route)
        return {"weight_version": self.policy_version}

    def generate(self, payload):
        return self._generate(payload, background=False)

    def generate_draft(self, payload):
        return self._generate(payload, background=True, resident_only=True)

    def generate_evaluation(self, payload):
        return self._generate(payload, background=False, resident_only=True)

    def _generate(self, payload, *, background, resident_only=False):
        def available():
            start = self.shared_engine_count if resident_only else 0
            return [
                i
                for i in range(start, len(self.engines))
                if i not in self._disabled
                and (
                    self.max_requests_per_engine is None
                    or self._active[i] < self.max_requests_per_engine
                )
            ]

        with self._capacity:
            if not background:
                self._foreground_waiting += 1
            try:
                self._capacity.wait_for(
                    lambda: (
                        self._ready
                        and not self._changing
                        and (not background or not self._foreground_waiting)
                        and available()
                    )
                )
                count = len(self.engines)
                index = min(
                    available(),
                    key=lambda i: (self._active[i], (i - self._cursor) % count),
                )
                self._active[index] += 1
                self._cursor = (index + 1) % count
                version = self.policy_version
            finally:
                if not background:
                    self._foreground_waiting -= 1
        try:
            result = self.engines[index]._request("generate", payload)
            return {
                **result,
                "splice_policy_version": version,
                "splice_engine_index": index,
            }
        finally:
            with self._capacity:
                self._active[index] -= 1
                self._capacity.notify_all()
