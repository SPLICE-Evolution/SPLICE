"""SPLICE knowledge state with explicit, independently recorded policy updates."""

from dataclasses import replace

from ...core.models import AgentContext, UpdateResult
from ...runtime.training.guidance_monitor import guidance_statistics
from ..policy import PolicyMethod
from .method import Splice


class TrainableSplice(Splice, PolicyMethod):
    def __init__(self, *, updater, session, store, teachers):
        super().__init__(updater=updater)
        self.session, self.store, self.teachers = session, store, teachers

    def initialize(self, model):
        state = super().initialize(model)
        return replace(
            state,
            metadata={
                **state.metadata,
                "evolution_protocol": "splice_contrastive_training",
                "policy_updates": 0,
            },
        )

    def prepare_context(self, task, state):
        if state.skill is None:
            return AgentContext()
        return super().prepare_context(task, state)

    def train_with_guidance(self, *, parent, batch, guidance, step):
        result = self.session.contrastive_train(
            update_id=f"splice-policy-step{step:04d}",
            parent=self.checkpoint(parent),
            batch=batch,
            guidance=guidance,
        )
        state = self.with_checkpoint(parent, result.checkpoint)
        state = replace(state, metadata={**state.metadata, "policy_updates": step})
        details = {"mode": guidance["mode"], "metrics": result.metrics}
        root = f"training/updates/splice-policy-step{step:04d}"
        native_ref = f"{root}/native_optimizer_metrics.json"
        if self.store.exists(native_ref):
            details["native_optimizer_metrics"] = self.store.read_json(native_ref)
        if guidance.get("refresh_each_minibatch"):
            refreshed = self.store.read_json(f"{root}/refreshed_guidance.json")
            details["guidance_monitor"] = guidance_statistics(batch, refreshed)
        return UpdateResult(state, details)
