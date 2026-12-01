"""Durable model request/response records without transport credentials."""

import time
from dataclasses import replace
from pathlib import Path
from threading import Lock

from ...artifacts import ArtifactStore
from ..errors import InferenceResponseError


class AuditedClient:
    def __init__(self, client, root: Path):
        self.client = client
        self.config = client.config
        self.store = ArtifactStore(root)
        self._lock = Lock()
        self._index = max(
            (int(p.stem[5:]) for p in root.glob("call_*.json")), default=0
        )

    def complete(self, **request):
        with self._lock:
            self._index += 1
            reference = f"call_{self._index:06d}.json"
        record = {"started_at_ms": int(time.time() * 1000), "request": request}
        self.store.write_json(reference, {**record, "status": "running"})
        try:
            response = replace(
                self.client.complete(**request),
                request_ref=str(self.store.path(reference)),
            )
        except Exception as exc:
            # Record, then propagate the original error; never convert programmer errors to model failures.
            self.store.write_json(
                reference,
                {
                    **record,
                    "status": "error",
                    "ended_at_ms": int(time.time() * 1000),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    **(
                        {"context_budget": exc.context_budget}
                        if hasattr(exc, "context_budget")
                        else {}
                    ),
                    **(
                        {"response": exc.response}
                        if isinstance(exc, InferenceResponseError)
                        else {}
                    ),
                },
            )
            raise
        self.store.write_json(
            reference,
            {
                **record,
                "status": "ok",
                "ended_at_ms": int(time.time() * 1000),
                "response": response,
            },
        )
        return response
