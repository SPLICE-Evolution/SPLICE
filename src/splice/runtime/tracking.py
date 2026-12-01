"""Local metrics, with optional explicitly enabled W&B publication."""

from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(frozen=True)
class TrackingConfig:
    mode: str = "disabled"
    project: str = "splice"
    entity: str | None = None
    group: str | None = None

    def __post_init__(self):
        if self.mode not in {"disabled", "offline", "online"}:
            raise ValueError("tracking mode must be disabled, offline, or online")


class RunTracker:
    def __init__(self, *, store, run_id, config, run_config, sdk=None):
        self.store, self.run_id, self.config = store, run_id, config
        self.run = None
        self.pending = {}
        self.deferred = False
        self.sdk = sdk

    def record(self, event_id, metrics, *, summary=None):
        event = {"event_id": event_id, "metrics": metrics, "summary": summary or {}}
        self.store.write_json(f"metrics/{event_id}.json", event)
        self.pending[event_id] = event
        self.flush()

    def flush(self):
        if self.config.mode == "disabled":
            self.pending.clear()
            return
        if self.deferred or not self.pending:
            return
        if self.run is None:
            if self.sdk is None:
                import wandb

                self.sdk = wandb
            self.run = self.sdk.init(
                project=self.config.project,
                entity=self.config.entity,
                group=self.config.group,
                id=self.run_id,
                name=self.run_id,
                mode=self.config.mode,
                dir=str(self.store.root),
            )
        for event in self.pending.values():
            self.run.log(event["metrics"])
            self.run.summary.update(event["summary"])
        self.pending.clear()

    def hold_publication(self):
        self.deferred = True

    def publish_pending(self):
        self.deferred = False
        self.flush()

    @contextmanager
    def defer_publication(self):
        self.hold_publication()
        yield
        self.publish_pending()

    def close(self, *, exit_code=0):
        self.flush()
        if self.run is not None:
            self.run.finish(exit_code=exit_code)
