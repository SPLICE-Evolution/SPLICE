"""Route unchanged token requests and verify every replica at policy boundaries."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from threading import Condition, Lock

from .session import SGLangWeights


class SGLangEnginePool:
    def __init__(
        self,
        serving,
        urls,
        *,
        max_requests_per_engine=None,
        weight_factory=SGLangWeights,
    ):
        if not urls:
            raise ValueError("an engine pool cannot be empty")
        if max_requests_per_engine is not None and (
            type(max_requests_per_engine) is not int or max_requests_per_engine < 1
        ):
            raise ValueError("per-engine request capacity must be a positive integer")
        self.max_requests_per_engine = max_requests_per_engine
        self.engines = [weight_factory(replace(serving, base_url=url)) for url in urls]
        self._lock = Lock()
        self._capacity = Condition(self._lock)
        self._active = [0] * len(self.engines)
        self._cursor = 0
        self._changing = False
        self._ready = False

    def _all(self, call):
        # All requests finish before the boundary returns, including on failure.
        with ThreadPoolExecutor(max_workers=len(self.engines)) as executor:
            return list(executor.map(call, self.engines))

    @contextmanager
    def _boundary(self):
        with self._lock:
            if self._changing or any(self._active):
                raise RuntimeError("cannot change policy while generation is active")
            self._changing = True
            self._ready = False
        try:
            yield
        except BaseException:
            raise
        else:
            with self._lock:
                self._ready = True
        finally:
            with self._lock:
                self._changing = False

    def activate(self, checkpoint):
        with self._boundary():
            self._all(lambda engine: engine.activate(checkpoint))

    def suspend(self):
        with self._lock:
            if self._changing or any(self._active):
                raise RuntimeError("cannot release GPUs while generation is active")
            self._ready = False

    def _request(self, route):
        if route != "get_weight_version":
            raise ValueError("pool control supports only complete policy verification")
        with self._boundary():
            versions = self._all(lambda engine: engine._request(route))
            if not versions[0].get("weight_version") or any(
                row != versions[0] for row in versions[1:]
            ):
                raise RuntimeError("rollout engines disagree on the active policy")
        return versions[0]

    def generate(self, payload):
        with self._capacity:
            while True:
                if self._changing or not self._ready:
                    raise RuntimeError(
                        "rollout pool has no fully verified active policy"
                    )
                if self.max_requests_per_engine is None or min(self._active) < (
                    self.max_requests_per_engine
                ):
                    break
                self._capacity.wait()
            count = len(self.engines)
            index = min(
                range(count),
                key=lambda i: (self._active[i], (i - self._cursor) % count),
            )
            self._active[index] += 1
            self._cursor = (index + 1) % count
        try:
            # No retry on another engine: never silently resample a failed request.
            return self.engines[index]._request("generate", payload)
        finally:
            with self._capacity:
                self._active[index] -= 1
                self._capacity.notify()
