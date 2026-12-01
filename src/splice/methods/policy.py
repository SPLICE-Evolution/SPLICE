"""Policy checkpoint operations used by trainable SPLICE."""

from dataclasses import replace

from ..core.models import ModelState
from ..runtime.training.records import policy_from_mapping


class PolicyMethod:
    def checkpoint(self, state):
        if self.store is None or not state.model.checkpoint_ref:
            raise ValueError("policy state requires its explicit checkpoint manifest")
        return policy_from_mapping(self.store.read_json(state.model.checkpoint_ref))

    def activate(self, state):
        if self.session is None:
            raise RuntimeError(
                "policy activation requires a configured training session"
            )
        self.session.activate(self.checkpoint(state))

    def commit_checkpoint(self, state, *, retention):
        self.session.commit_checkpoint(self.checkpoint(state), retention=retention)

    def persist(self, state):
        checkpoint = self.session.persist(self.checkpoint(state))
        ref = self.store.ensure_json(
            f"training/checkpoints/{checkpoint.policy_version}.json", checkpoint
        )
        # Persistence changes storage, not the policy, method revision or skills.
        return replace(state, model=replace(state.model, checkpoint_ref=ref))

    def snapshot(self, state, *, commit=True):
        checkpoint = self.session.snapshot(self.checkpoint(state))
        ref = self.store.ensure_json(
            f"training/checkpoints/{checkpoint.policy_version}.json", checkpoint
        )
        saved = replace(state, model=replace(state.model, checkpoint_ref=ref))
        self.store.ensure_json(
            f"training/snapshots/step_{checkpoint.optimizer_step:04d}/state.json", saved
        )
        if commit:
            self.session.commit_snapshot(checkpoint)
        # Keep the caller's live state as the next update's parent.
        return saved

    def restore_snapshot(self, state, saved, *, completed_updates):
        self.session.restore_snapshot(
            self.checkpoint(state),
            self.checkpoint(saved),
            completed_updates=completed_updates,
        )

    def with_checkpoint(self, parent, checkpoint):
        ref = self.store.ensure_json(
            f"training/policies/{checkpoint.policy_version}.json", checkpoint
        )
        return replace(
            parent,
            revision=parent.revision + 1,
            model=ModelState(
                version=checkpoint.policy_version,
                checkpoint_ref=ref,
                metadata={
                    **parent.model.metadata,
                    "base_model_id": checkpoint.base_model_id,
                    "optimizer_step": checkpoint.optimizer_step,
                },
            ),
        )
