"""Adaptive external evolution and multi-batch knowledge internalization."""

import math
from dataclasses import dataclass, replace
from urllib.parse import quote

from ..core.models import AggregateScore, Split, StepResult
from ..core.rollouts import RolloutPlan, RolloutSpec
from ..core.serialization import method_state_from_dict, to_primitive
from ..methods.splice.document import files_from_skill, truncate_knowledge
from ..runtime.errors import DistillationProviderBlocked
from ..runtime.training.capture import rollout_from_episode
from ..runtime.training.contrastive import ContrastiveConfig
from ..runtime.training.guidance_monitor import guidance_statistics
from ..runtime.training.records import PolicyTrainingBatch
from ..runtime.training.reward_gap import (
    reward_switching_decision,
)
from .common import fixed_eval_batch, load_step_history
from .final_evaluation import record_final_test_seeds, validate_final_test_seeds
from .internalization import (
    collect_phase_negative,
    empty_knowledge,
    record_knowledge_revision,
    stream_batch,
)
from .splice_joint_evolution import (
    SpliceEvolutionConfig,
    SpliceJointEvolution,
    shared_views,
)


@dataclass(frozen=True, slots=True)
class SpliceContrastiveTrainingConfig(SpliceEvolutionConfig):
    epochs: int = 3
    train_batch_size: int = 8
    train_schedule: str = "epoch_shuffle"
    student_batch_size: int = 8
    student_seed: int = 20260831
    student_replicates: int = 8
    mixed_rollout: bool = True
    use_negative_doc: bool = True
    reject_patience: int = 2
    min_train_batches: int = 3
    max_train_batches: int = 5
    reward_gap_check_interval: int = 1
    reward_gap_threshold: float = 0.03
    refresh_guidance_each_minibatch: bool = True
    inherit_knowledge: bool = True
    distillation_coefficient: float = 0.3
    contrastive_ratio_clip: float = 0.2
    csd_token_gate: str = "adaptive"
    csd_joint_logprob_threshold: float | None = None
    checkpoint_interval: int = 10
    final_validation: bool = False
    reward_metric: str = "soft"
    test_size: int = 0
    test_seed: int = 4001
    test_replicates: int = 1
    final_test_seeds: tuple[int, ...] = ()

    def __post_init__(self):
        SpliceEvolutionConfig.__post_init__(self)
        object.__setattr__(
            self,
            "final_test_seeds",
            validate_final_test_seeds(
                self.final_test_seeds,
                test_seed=self.test_seed,
                test_size=self.test_size,
            ),
        )
        sizes = (
            self.epochs,
            self.student_batch_size,
            self.student_replicates,
            self.min_train_batches,
            self.max_train_batches,
            self.checkpoint_interval,
        )
        if any((type(v) is not int or v < 1 for v in sizes)):
            raise ValueError(
                "batch sizes, phase limits and checkpoint interval must be positive integers"
            )
        if self.student_replicates < 4 or self.student_replicates % 2:
            raise ValueError("mixed rollout requires an even G >= 4")
        if self.reject_patience != 2:
            raise ValueError("negative collection requires two stalled rounds")
        if (
            self.mixed_rollout is not True
            or self.refresh_guidance_each_minibatch is not True
        ):
            raise ValueError("training requires refreshed mixed rollout")
        if self.reward_gap_check_interval != 1 or self.reward_metric != "soft":
            raise ValueError("training requires raw soft reward gates every batch")
        if (
            not math.isfinite(self.reward_gap_threshold)
            or not 0 <= self.reward_gap_threshold <= 1
        ):
            raise ValueError("reward gap threshold must be in [0, 1]")
        if self.min_train_batches > self.max_train_batches:
            raise ValueError("training minimum exceeds maximum")
        if type(self.student_seed) is not int:
            raise ValueError("student seed must be an integer")
        if any(
            (
                type(v) is not bool
                for v in (
                    self.use_negative_doc,
                    self.inherit_knowledge,
                    self.final_validation,
                )
            )
        ):
            raise ValueError("knowledge and evaluation flags must be booleans")
        if self.train_schedule != "epoch_shuffle":
            raise ValueError("training uses epoch shuffle sampling")
        if (
            type(self.test_size) is not int
            or self.test_size < 0
            or type(self.test_seed) is not int
            or (type(self.test_replicates) is not int)
            or (self.test_replicates < 1)
        ):
            raise ValueError("invalid final test settings")
        self.loss_config()

    def loss_config(self):
        return ContrastiveConfig(
            coefficient=self.distillation_coefficient,
            ratio_clip=self.contrastive_ratio_clip,
            token_gate=self.csd_token_gate,
            refresh_each_minibatch=self.refresh_guidance_each_minibatch,
            joint_logprob_threshold=self.csd_joint_logprob_threshold,
        )

    def training_batch_upper_bound(self, task_count):
        """Size the resident trainer for the data budget, not a stopping rule."""
        return self.epochs * (
            (task_count + self.student_batch_size - 1) // self.student_batch_size
        )

    @property
    def checkpoint_retention(self):
        return "recovery"

    @property
    def evaluates_final_test(self):
        return True

    @property
    def rollout_with_skill(self):
        return False


def content(state):
    return "" if state.skill is None else files_from_skill(state.skill)["SKILL.md"]


class SpliceContrastiveTraining(SpliceJointEvolution):
    def __init__(
        self,
        *,
        tracker=None,
        teacher_benchmark=None,
        before_training=None,
        prepared_phase=None,
        stop_after_batches=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if teacher_benchmark is not None:
            raise ValueError(
                "SPLICE teachers score student prefixes, not separate rollouts"
            )
        self.tracker = tracker
        self.before_training = before_training
        self.prepared_phase = prepared_phase
        if stop_after_batches is not None and (
            type(stop_after_batches) is not int or stop_after_batches < 1
        ):
            raise ValueError("stop_after_batches must be a positive integer")
        self.stop_after_batches = stop_after_batches

    def validate_execution_window(self):
        """Partial execution still ends at a complete recovery boundary."""
        pass

    def _run(self, *, initial):
        if self.stop_after_batches is not None:
            self.validate_execution_window()
        if self.prepared_phase is not None:
            limit = self.method.updater.knowledge_max_chars
            self.prepared_phase = {
                **self.prepared_phase,
                "positive": truncate_knowledge(self.prepared_phase["positive"], limit),
                "negative": {
                    **self.prepared_phase["negative"],
                    "content": truncate_knowledge(
                        self.prepared_phase["negative"]["content"], limit
                    ),
                },
            }
        self.store.ensure_json("initial/state.json", initial)
        self.store.ensure_json("initial/protocol.json", self.config)
        self.store.ensure_json("initial/prepared_phase.json", self.prepared_phase)
        self.validation_batch = fixed_eval_batch(
            self.benchmark,
            split=Split.SELECTION,
            size=self.config.selection_size,
            seed=self.config.selection_seed,
            replicate_count=self.config.selection_replicates,
        )
        if len(self.validation_batch.task_ids) != self.config.selection_size:
            raise ValueError("validation split is smaller than the configured size")
        self.training_task_ids = tuple(
            (t.task_id for t in self.benchmark.load_tasks(Split.TRAIN))
        )
        if len(set(self.training_task_ids)) < max(
            self.config.train_batch_size, self.config.student_batch_size
        ):
            raise ValueError("train split cannot supply a full evolve or student batch")
        self.task_budget = self.config.epochs * len(self.training_task_ids)
        self.store.ensure_json(
            "initial/budget.json",
            {
                "epochs": self.config.epochs,
                "train_task_count": len(self.training_task_ids),
                "task_budget": self.task_budget,
            },
        )
        if self.store.exists("training/final/retained.json"):
            from ..runtime.training.slime.retention import verify_publication

            manifest = verify_publication(
                self.store.read_json("training/final/retained.json")["path"],
                check_hashes=False,
            )
            final_state = method_state_from_dict(manifest["state"])
            self.method.activate(final_state)
            if self.config.final_validation:
                self.final_validation(final_state)
            if self.config.test_size:
                self.final_test(final_state)
            return (
                final_state,
                load_step_history(
                    self.store, manifest["progress"]["train_batches"] + 1
                ),
            )
        progress = {
            "phase": 1,
            "stage": "evolve",
            "evolve_rounds": 0,
            "phase_evolve_rounds": 0,
            "train_batches": 0,
            "cursor": 0,
            "evolve_cursor": 0,
            "task_budget": self.task_budget,
            "rejected_roots": [],
            "phase_scores": [],
            "negative_ref": None,
            "edit_seed": None,
        }
        state = empty_knowledge(initial, 1)
        if self.prepared_phase is not None:
            prepared = self.prepared_phase
            if (
                prepared["policy_version"] != initial.model.version
                or not prepared["positive"]
            ):
                raise ValueError(
                    "prepared phase needs a positive doc on the same initial policy"
                )
            state = self.method.knowledge_state(
                state,
                {"SKILL.md": prepared["positive"]},
                step=0,
                suffix="-prepared",
                max_chars=self.method.updater.knowledge_max_chars,
            )
            progress.update(stage="prepare", cursor=prepared["cursor"])
        event = 0
        while self.store.exists(f"adaptive/events/event_{event + 1:06d}/commit.json"):
            event += 1
            commit = self.store.read_json(
                f"adaptive/events/event_{event:06d}/commit.json"
            )
            state = method_state_from_dict(commit["state"])
            progress = commit["progress"]
        history = load_step_history(self.store, progress["train_batches"] + 1)
        if (
            self.stop_after_batches is not None
            and progress["train_batches"] > self.stop_after_batches
        ):
            raise ValueError("execution window ends before already committed training")
        pending = f"steps/step_{progress['train_batches'] + 1:04d}/policy_update.json"
        live = (
            method_state_from_dict(self.store.read_json(pending)["candidate"])
            if self.store.exists(pending)
            else state
        )
        self.active_stage = "adaptive/activate_live_policy"
        recovery_ref = "training/recovery/latest.json"
        if self.config.checkpoint_interval and self.store.exists(recovery_ref):
            recovery = self.store.read_json(recovery_ref)
            if self.method.session.current is None:
                saved_live = method_state_from_dict(recovery["state"])
                if live.model != saved_live.model:
                    raise RuntimeError(
                        "live state is newer than the latest checkpoint; restore its complete recovery bundle"
                    )
                self.method.restore_snapshot(
                    saved_live,
                    method_state_from_dict(recovery["saved_state"]),
                    completed_updates=recovery["completed_updates"],
                )
        self.method.activate(live)
        for record in history:
            self.record_step(record)
        while progress["cursor"] < self.task_budget and (
            self.stop_after_batches is None
            or progress["train_batches"] < self.stop_after_batches
        ):
            stage = progress["stage"]
            if stage == "evolve":
                state, sampling = self.evolve_round(state, progress)
            elif stage == "prepare":
                self.prepare_training(state, progress)
                sampling = None
            elif stage == "training":
                state, record, sampling = self.training_batch(state, progress)
                history.append(record)
            else:
                raise ValueError(f"unknown internalization stage: {stage}")
            event += 1
            self.store.ensure_json(
                f"adaptive/events/event_{event:06d}/commit.json",
                {
                    "event": event,
                    "completed_stage": stage,
                    "state": state,
                    "progress": progress,
                    "sampling": sampling,
                },
            )
            self.store.write_json(
                "adaptive/progress.json", {"state": state, **progress}
            )
            self.store.write_json("training/latest_state.json", state)
            if stage == "training":
                self.record_step(record)
                if self.config.checkpoint_interval and (
                    progress["train_batches"] % self.config.checkpoint_interval == 0
                    or progress["cursor"] == self.task_budget
                    or progress["train_batches"] == self.stop_after_batches
                ):
                    self.save_recovery_checkpoint(state, progress, event)
        if progress["cursor"] < self.task_budget:
            self.store.ensure_json(
                f"training/windows/step_{progress['train_batches']:04d}.json",
                {
                    "state": state,
                    "progress": progress,
                    "stop_reason": "execution_window_complete",
                    "full_training_budget_exhausted": False,
                },
            )
            flush = getattr(self.method.session, "flush_checkpoint_backups", None)
            if flush is not None:
                flush()
            return (state, history)
        state = self.finish_training(state, progress)
        state = self.retain_final_checkpoint(state, progress)
        self.method.activate(state)
        self.store.write_json("training/selected_state.json", state)
        self.store.write_json(
            "final/evolution.json",
            {"final_state": state, **progress, "stop_reason": "task_budget_exhausted"},
        )
        self.method.updater.materialize(
            "final/knowledge", files_from_skill(state.skill)
        )
        if self.config.final_validation:
            self.final_validation(state)
        if self.config.test_size:
            self.final_test(state)
        flush = getattr(self.method.session, "flush_checkpoint_backups", None)
        if flush is not None:
            flush()
        return (state, history)

    def finish_training(self, state, progress):
        return state

    def retain_final_checkpoint(self, state, progress):
        """Bind the final admitted K to a durable complete model before evaluation."""
        from ..runtime.training.records import PolicyCheckpoint
        from ..runtime.training.slime.retention import publish_checkpoint

        latest = self.store.read_json("training/recovery/latest.json")
        checkpoint = PolicyCheckpoint.from_mapping(latest["checkpoint"])
        if (
            checkpoint.optimizer_step != state.model.metadata["optimizer_step"]
            or checkpoint.policy_version != state.model.version
        ):
            raise RuntimeError(
                "final model is missing; an earlier checkpoint cannot replace it"
            )
        reference = self.store.ensure_json("training/final/checkpoint.json", checkpoint)
        final_state = replace(
            state, model=replace(state.model, checkpoint_ref=reference)
        )
        boundary = {
            **latest,
            "state": final_state,
            "saved_state": final_state,
            "progress": progress,
        }
        publish_checkpoint(
            self.store, checkpoint, self.method.session.config, boundary, final=True
        )
        return final_state

    def save_recovery_checkpoint(self, state, progress, event):
        from ..runtime.training.slime.recovery import retain_snapshot

        self.active_stage = "adaptive/save_recovery_checkpoint"
        saved = self.method.snapshot(state, commit=False)
        checkpoint = self.method.checkpoint(saved)
        self.store.write_json(
            "training/recovery/latest.json",
            {
                "schema": "splice.training-recovery.v1",
                "event": event,
                "state": state,
                "saved_state": saved,
                "progress": progress,
                "checkpoint": checkpoint,
                "completed_updates": self.method.session.completed_updates,
            },
        )
        self.method.session.commit_snapshot(checkpoint)
        retain_snapshot(self.store, checkpoint)

    def sample(self, progress, *, role):
        student = role == "student"
        cursor_key = "cursor" if student else "evolve_cursor"
        batch, cursor, padding = stream_batch(
            self.benchmark.name,
            self.training_task_ids,
            cursor=progress[cursor_key],
            size=self.config.student_batch_size
            if student
            else self.config.train_batch_size,
            seed=self.config.student_seed if student else self.config.train_seed,
            replicates=self.config.student_replicates
            if student
            else self.config.train_replicates,
            role=role,
        )
        return (
            batch,
            {
                "role": role,
                "cursor_before": progress[cursor_key],
                "cursor_after": cursor,
                "padding_task_ids": padding,
                "batch": batch,
            },
        )

    def evolve_round(self, parent, progress):
        if self.config.inherit_knowledge and progress["phase_evolve_rounds"] == 0:
            parent = self.start_evolve_phase(parent, progress)
        step = progress["evolve_rounds"] + 1
        root = f"evolve/round_{step:04d}"
        self.store.ensure_json(f"{root}/parent_state.json", parent)
        editing_parent = parent
        if self.config.inherit_knowledge and progress["edit_seed"] is not None:
            editing_parent = method_state_from_dict(
                {**to_primitive(parent), "skill": progress["edit_seed"]}
            )
        self.store.ensure_json(f"{root}/editing_parent_state.json", editing_parent)
        batch, sampling = self.sample(progress, role="evolve")
        self.store.ensure_json(f"{root}/sampling.json", sampling)
        self.method.activate(parent)
        train, _ = self.rollout(parent, batch, step, f"{root}/train")
        if any((not row.valid_for_learning for row in train)):
            raise ValueError("incomplete learning evidence in external baseline")
        experiences = [self.benchmark.project_evidence(r) for r in train]
        self.store.ensure_json(f"{root}/train/evidence.json", experiences)
        try:
            update = self.consistency_update(
                parent=editing_parent,
                batch=batch,
                train=train,
                experiences=experiences,
                views=shared_views(experiences, n=self.config.branches),
                step=step,
                root=root,
            )
        except DistillationProviderBlocked as error:
            self.store.ensure_json(
                f"{root}/gate.json",
                {
                    "accepted": False,
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "committed_state": parent,
                },
            )
            progress.update(
                evolve_rounds=step,
                evolve_cursor=sampling["cursor_after"],
                phase_evolve_rounds=progress["phase_evolve_rounds"] + 1,
                rejected_roots=[],
            )
            return (parent, sampling)
        self.store.ensure_json(f"{root}/update.json", update)
        record_knowledge_revision(
            self.store, parent=editing_parent, candidate=update.candidate, root=root
        )
        before = self.evaluate_knowledge(parent, step)
        changed = content(update.candidate) != content(parent)
        score = self.evaluate_knowledge(update.candidate, step) if changed else before
        accepted = changed and score.hard > before.hard and (score.soft >= before.soft)
        state = update.candidate if accepted else parent
        if accepted and content(state):
            progress["edit_seed"] = to_primitive(state.skill)
        self.store.ensure_json(
            f"{root}/gate.json",
            {
                "accepted": accepted,
                "status": "accepted"
                if accepted
                else "rejected"
                if changed
                else "no_update",
                "parent_score": before,
                "candidate_score": score,
                "committed_state": state,
            },
        )
        progress["rejected_roots"] = (
            []
            if accepted
            else (progress["rejected_roots"] + [root])[-self.config.reject_patience :]
        )
        progress.update(
            evolve_rounds=step,
            evolve_cursor=sampling["cursor_after"],
            phase_evolve_rounds=progress["phase_evolve_rounds"] + 1,
        )
        if len(progress["rejected_roots"]) == self.config.reject_patience:
            progress["stage"] = "prepare"
        return (state, sampling)

    def start_evolve_phase(self, state, progress):
        """Reassess inherited knowledge under the current model's fixed Val."""
        if content(state):
            progress["edit_seed"] = to_primitive(state.skill)
        bare = empty_knowledge(state, progress["phase"])
        seed = (
            method_state_from_dict(
                {**to_primitive(state), "skill": progress["edit_seed"]}
            )
            if progress["edit_seed"] is not None
            else None
        )
        self.method.activate(state)
        before = self.evaluate_knowledge(bare, progress["train_batches"])
        inherited = (
            self.evaluate_knowledge(seed, progress["train_batches"]) if seed else None
        )
        accepted = (
            inherited is not None
            and inherited.hard > before.hard
            and (inherited.soft >= before.soft)
        )
        incumbent = seed if accepted else bare
        self.store.ensure_json(
            f"phases/phase_{progress['phase']:04d}/entry.json",
            {
                "model": state.model,
                "bare_score": before,
                "inherited_score": inherited,
                "edit_seed": progress["edit_seed"],
                "inherited_is_incumbent": accepted,
                "accepted_best": incumbent,
                "counts_as_new_proposal_acceptance": False,
            },
        )
        return incumbent

    def prepare_training(self, state, progress):
        root = f"phases/phase_{progress['phase']:04d}"
        self.store.ensure_json(f"{root}/initial_state.json", state)
        self.store.ensure_json(f"{root}/initial_progress.json", progress)
        negative_ref = f"{root}/negative/result.json"
        if not self.store.exists(negative_ref):
            if not self.config.use_negative_doc:
                self.store.ensure_json(
                    negative_ref, {"content": "", "reason": "disabled_by_config"}
                )
            elif self.prepared_phase is not None and progress["phase"] == 1:
                self.store.ensure_json(negative_ref, self.prepared_phase["negative"])
            else:
                self.active_stage = f"{root}/negative"
                collect_phase_negative(
                    self,
                    parent=state,
                    roots=progress["rejected_roots"],
                    destination=f"{root}/negative",
                )
        negative = self.store.read_json(negative_ref)
        if self.before_training is not None:
            review_ref = f"{root}/readiness.json"
            if not self.store.exists(review_ref):
                self.active_stage = f"{root}/readiness"
                review = self.before_training(
                    protocol=self, state=state, negative=negative, root=root
                )
                self.store.ensure_json(review_ref, review)
            if self.store.read_json(review_ref)["passed"] is not True:
                raise RuntimeError(
                    "negative readiness failed; no training is allowed in this experiment"
                )
        progress.update(stage="training", phase_scores=[], negative_ref=negative_ref)

    def training_batch(self, parent, progress):
        step = progress["train_batches"] + 1
        root = f"steps/step_{step:04d}"
        batch, sampling = self.sample(progress, role="student")
        self.store.ensure_json(f"{root}/sampling.json", sampling)
        policy_ref = f"{root}/policy_update.json"
        if not self.store.exists(policy_ref):
            parent, students = self.collect_students(
                parent, progress, batch, step, root
            )
            self.store.ensure_json(f"{root}/parent_state.json", parent)
            policy = PolicyTrainingBatch(
                batch_id=batch.batch_id,
                policy_version=parent.model.version,
                group_size=batch.replicate_count,
                rollouts=tuple(
                    (
                        rollout_from_episode(
                            r, store=self.store, reward_metric=self.config.reward_metric
                        )
                        for r in students
                    )
                ),
            )
            self.store.ensure_json(f"{root}/student/policy_batch.json", policy)
            reward_gate = None
            from ..runtime.training.mixed_rollout import task_reward_gates

            reward_gate = task_reward_gates(
                policy, batch_threshold=self.config.reward_gap_threshold
            )
            self.store.ensure_json(f"{root}/reward_gate.json", reward_gate)
            self.publish_training_experience(parent, batch, students, reward_gate, root)
            csd_disabled = reward_gate["active_tasks"] == 0
            reference = self.store.read_json(progress["negative_ref"])["content"]
            negative = (
                reference
                if self.config.use_negative_doc
                and content(parent)
                and reference
                and (not csd_disabled)
                else None
            )
            roles = {
                "phase": progress["phase"],
                "model": parent.model,
                "best_knowledge_version": parent.skill.version,
                "positive_used": bool(content(parent)) and (not csd_disabled),
                "negative_used": bool(negative),
                "negative_enabled": self.config.use_negative_doc,
                "negative_ref": progress["negative_ref"],
                "distillation_coefficient": self.config.distillation_coefficient,
                "negative_gate": "clip(-u*v,0,1)",
                "rollout_with_skill": False,
                "mixed_rollout": True,
                "rollout_condition": "mixed" if content(parent) else "bare",
                "grpo_context": "per_trajectory",
                "csd_context": "bare",
                "csd_on_policy_sampling": True,
                "csd_disabled_by_current_probe": csd_disabled and reward_gate is None,
                "csd_disabled_by_task_gates": reward_gate is not None
                and reward_gate["positive_task_gate_count"] == 0,
                "csd_disabled_by_batch_gap": reward_gate is not None
                and reward_gate["csd_disabled_by_batch_gap"],
            }
            self.store.ensure_json(f"{root}/teachers/roles.json", roles)
            self.active_stage = f"{root}/teachers/scoring"
            signals = self.method.teachers.score(
                batch=policy,
                episodes=students,
                best=content(parent) if not csd_disabled else None,
                worst=negative,
                config=self.config.loss_config(),
                root=f"{root}/teachers/scoring",
                **{"reward_gate": reward_gate} if reward_gate is not None else {},
            )
            self.active_stage = f"{root}/parameter_update"
            trained = self.method.train_with_guidance(
                parent=parent, batch=policy, guidance=signals, step=step
            )
            self.store.ensure_json(
                f"{root}/guidance_monitor.json",
                trained.details["guidance_monitor"]
                if signals.get("refresh_each_minibatch")
                else guidance_statistics(policy, signals),
            )
            self.store.ensure_json(policy_ref, trained)
        parent = method_state_from_dict(
            self.store.read_json(f"{root}/parent_state.json")
        )
        trained = self.store.read_json(policy_ref)
        state = method_state_from_dict(trained["candidate"])
        self.active_stage = f"{root}/activate_new_checkpoint"
        self.method.activate(state)
        diagnostic = None
        monitor = self.store.read_json(f"{root}/guidance_monitor.json")
        scores = progress["phase_scores"] + [monitor["D"]]
        probe_ref = f"{root}/reward_probe/comparison.json"
        probe = (
            self.store.read_json(probe_ref) if self.store.exists(probe_ref) else None
        )
        reward_gate = self.store.read_json(f"{root}/reward_gate.json")
        if content(parent):
            probe = {
                **reward_gate,
                "timing": "mixed_rollout_before_update_decision_after_commit",
                "threshold": self.config.reward_gap_threshold,
                "phase_training_batch": len(scores),
                "training_batch": step,
                "phase": progress["phase"],
            }
        decision = reward_switching_decision(
            batch_number=len(scores),
            best_present=bool(content(parent)),
            probe=probe,
            threshold=self.config.reward_gap_threshold,
            minimum=self.config.min_train_batches,
            maximum=self.config.max_train_batches,
        )
        if sampling["cursor_after"] == self.task_budget:
            decision.update(switch=False, reason="training_budget_exhausted")
        self.store.ensure_json(f"{root}/switching.json", decision)
        record = StepResult(
            step,
            parent,
            state,
            state,
            AggregateScore(**self.store.read_json(f"{root}/student/score.json")),
            None,
            None,
            True,
            {
                **trained["details"],
                "phase": progress["phase"],
                "diagnostic": diagnostic,
                "teacher_roles": self.store.read_json(f"{root}/teachers/roles.json"),
                "guidance_monitor": {
                    k: v for k, v in monitor.items() if k not in ("groups", "episodes")
                },
                "switching": decision,
                "reward_probe": probe,
                "reward_gate": reward_gate,
                "csd_mask": None,
            },
        )
        self.store.ensure_json(f"{root}/record.json", record)
        self.store.ensure_json(f"checkpoints/step_{step:04d}.json", state)
        self.store.ensure_json(
            f"{root}/commit.json",
            {
                "step": step,
                "status": "completed",
                "committed_state": state,
                "policy_update_ref": policy_ref,
            },
        )
        progress.update(
            train_batches=step, cursor=sampling["cursor_after"], phase_scores=scores
        )
        if decision["switch"] and progress["cursor"] < self.task_budget:
            self.store.ensure_json(
                f"phases/phase_{progress['phase']:04d}/final.json",
                {"state": state, "switching": decision, "training_batch": step},
            )
            progress.update(
                phase=progress["phase"] + 1,
                stage="evolve",
                phase_scores=[],
                negative_ref=None,
                rejected_roots=[],
                phase_evolve_rounds=0,
            )
            if not self.config.inherit_knowledge:
                state = empty_knowledge(state, progress["phase"])
        return (state, record, sampling)

    def collect_students(self, parent, progress, batch, step, root):
        self.method.activate(parent)
        students, _ = self.rollout(parent, batch, step, f"{root}/student")
        return (parent, students)

    def publish_training_experience(self, parent, batch, students, reward_gate, root):
        """Asynchronous protocols publish completed rollouts before policy updates."""

    def record_step(self, record):
        if self.tracker is None:
            return
        details = record.update_details
        native = details.get("native_optimizer_metrics", [])
        final_step = record.committed.model.metadata["optimizer_step"]
        for index, row in enumerate(native):
            native_step = final_step - len(native) + index + 1
            self.tracker.record(
                f"optimizer-step-{native_step:06d}",
                {
                    **row,
                    "train/global_optimizer_step": native_step,
                    "protocol/training_batch": record.step,
                    "protocol/phase": details["phase"],
                },
            )
        metrics = {
            **{
                k: v
                for k, v in details["metrics"].items()
                if not native or not k.startswith("train/")
            },
            "protocol/training_batch": record.step,
            "protocol/phase": details["phase"],
            "train/global_optimizer_step": record.committed.model.metadata[
                "optimizer_step"
            ],
            "benchmark/curve/optimizer_step": record.committed.model.metadata[
                "optimizer_step"
            ],
            "skill/training_mode": details["mode"],
            **{
                f"guidance/{k}": v
                for k, v in details["guidance_monitor"].items()
                if v is not None
            },
        }
        if details["diagnostic"] is not None:
            for condition in ("bare", "positive"):
                metrics.update(
                    {
                        f"benchmark/val/{condition}_{k}": details["diagnostic"][
                            condition
                        ][k]
                        for k in ("hard", "soft")
                    }
                )
        for source, prefix in (
            ("reward_probe", "reward_probe"),
            ("reward_gate", "reward_gate"),
            ("csd_mask", "csd_mask"),
        ):
            if details[source] is not None:
                metrics.update(
                    {
                        f"{prefix}/{k}": v
                        for k, v in details[source].items()
                        if isinstance(v, (int, float, bool))
                    }
                )
        self.tracker.record(f"training-batch-{record.step:04d}", metrics)

    def final_validation(self, state):
        """Compare lambdas at the final policy without evolving K or changing weights."""
        step = state.metadata.get("policy_updates", 0)
        conditions = {}
        for label, evaluated in (
            ("bare", replace(state, skill=None)),
            ("positive", state),
        ):
            if label == "positive" and (not content(state)):
                conditions[label] = {**conditions["bare"], "reused_bare": True}
                continue
            root = f"validation/final/{label}"
            _, score = self.rollout(evaluated, self.validation_batch, step, root)
            conditions[label] = {
                "root": root,
                "score": score,
                "knowledge_version": evaluated.skill.version
                if evaluated.skill
                else None,
                "knowledge_present": bool(content(evaluated)),
            }
        self.store.ensure_json(
            "validation/final_conditions.json",
            {
                "model": state.model,
                "batch": self.validation_batch,
                "conditions": conditions,
            },
        )
        if self.tracker:
            metrics = {
                f"benchmark/final_val/{label}_{key}": getattr(row["score"], key)
                for label, row in conditions.items()
                for key in ("hard", "soft")
            }
            self.tracker.record("final-validation", metrics, summary=metrics)

    def final_test(self, state):
        evaluations = []
        for index, seed in enumerate(
            self.config.final_test_seeds or (self.config.test_seed,)
        ):
            prefix = "test" if index == 0 else f"test/seed_{seed}"
            conditions = self.final_test_seed(state, seed=seed, prefix=prefix)
            evaluations.append({"seed": seed, "conditions": conditions})
        if self.config.final_test_seeds:
            record_final_test_seeds(self.store, state, evaluations)

    def final_test_seed(self, state, *, seed, prefix):
        batch = fixed_eval_batch(
            self.benchmark,
            split=Split.TEST,
            size=self.config.test_size,
            seed=seed,
            replicate_count=self.config.test_replicates,
        )
        if len(batch.task_ids) != self.config.test_size:
            raise ValueError("test split is smaller than the configured size")
        step = state.metadata.get("policy_updates", 0)
        conditions = {}
        for label, evaluated in (
            ("bare", replace(state, skill=None)),
            ("positive", state),
        ):
            root = f"{prefix}/cycle_{step:04d}/{label}"
            if label == "positive" and (not content(state)):
                conditions[label] = {**conditions["bare"], "reused_bare": True}
                continue
            _, score = self.rollout(evaluated, batch, step, root)
            conditions[label] = {
                "root": root,
                "score": score,
                "knowledge_version": evaluated.skill.version
                if evaluated.skill
                else None,
                "knowledge_present": bool(content(evaluated)),
            }
        self.store.ensure_json(
            f"{prefix}/final_conditions.json",
            {"model": state.model, "batch": batch, "conditions": conditions},
        )
        if self.tracker:
            metrics = {
                f"benchmark/test/{label}_{key}": getattr(row["score"], key)
                for label, row in conditions.items()
                for key in ("hard", "soft")
            }
            event = "final-test" if prefix == "test" else f"final-test-seed-{seed}"
            if prefix != "test":
                metrics = {
                    key.replace(
                        "benchmark/test/", f"benchmark/test/seed_{seed}/"
                    ): value
                    for key, value in metrics.items()
                }
            self.tracker.record(event, metrics, summary=metrics)
        return conditions

    def evaluate_knowledge(self, state, step):
        identity = to_primitive(
            {
                "model": state.model,
                "content": content(state),
                "batch": self.validation_batch,
            }
        )
        index_ref = "knowledge_validation/index.json"
        entries = (
            self.store.read_json(index_ref) if self.store.exists(index_ref) else []
        )
        match = next((r for r in entries if r["identity"] == identity), None)
        if match is not None:
            return AggregateScore(**self.store.read_json(f"{match['root']}/score.json"))
        root = f"knowledge_validation/condition_{len(entries):04d}"
        _, score = self.rollout(state, self.validation_batch, step, root)
        entries.append({"identity": identity, "root": root})
        self.store.write_json(index_ref, entries)
        return score

    def execute_rollout(self, state, batch, step, root):
        tasks = {t.task_id: t for t in self.benchmark.load_tasks(batch.split)}
        student = root.endswith("/student")
        probe = root.endswith("/reward_probe/positive")
        attempts = []
        execution = f"{self.store.root.name}--{root.replace('/', '-')}"
        for index, task_id in enumerate(batch.task_ids):
            for rep in range(batch.replicate_count):
                sample_state = state
                if student and (rep < batch.replicate_count // 2 or not content(state)):
                    sample_state = replace(state, skill=None)
                context = self.method.prepare_context(tasks[task_id], sample_state)
                context = replace(
                    context,
                    metadata={
                        **context.metadata,
                        "rollout_role": "policy"
                        if student
                        else "reward_probe"
                        if probe
                        else "evaluation",
                        "rollout_seed": batch.seed,
                        **(
                            {
                                "rollout_condition": "best"
                                if content(sample_state)
                                else "bare"
                            }
                            if student
                            else {}
                        ),
                    },
                )
                attempts.append(
                    RolloutSpec(
                        f"{execution}--{quote(task_id, safe='')}--rep{rep:02d}",
                        task_id,
                        f"{execution}--{quote(task_id, safe='')}",
                        rep,
                        batch.seed + index * batch.replicate_count + rep
                        if student or probe
                        else batch.seed,
                        state.model.version,
                        sample_state.skill.version if content(sample_state) else None,
                        context,
                    )
                )
        plan = RolloutPlan(batch.batch_id, batch.split, step, tuple(attempts))
        self.store.ensure_json(f"{root}/plan.json", plan)
        before = to_primitive(state)
        results = self.benchmark.rollout_plan(
            plan,
            state=state,
            output_dir=self.store.path(f"{root}/episodes"),
            max_concurrency=self.config.max_concurrency,
        )
        if before != to_primitive(state) or {r.attempt_id for r in results} != {
            a.attempt_id for a in attempts
        }:
            raise ValueError("frozen rollout changed state or omitted attempts")
        return (results, self.benchmark.aggregate(results))
