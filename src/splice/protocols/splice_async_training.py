"""Continuous draft evolution with fixed-model admission at TRAIN boundaries."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path

from ..core.serialization import method_state_from_dict, to_primitive
from .async_evolution import ContinuousEvolution
from .async_negative import collect_recent_negative, remember_rejection
from .internalization import empty_knowledge
from .splice_contrastive_training import (
    SpliceContrastiveTraining,
    SpliceContrastiveTrainingConfig,
    content,
)


@dataclass(frozen=True, slots=True)
class SpliceAsyncTrainingConfig(SpliceContrastiveTrainingConfig):
    mixed_rollout: bool = True
    reward_gap_check_interval: int = 1
    reward_gap_threshold: float = 0.03
    refresh_guidance_each_minibatch: bool = True
    inherit_knowledge: bool = True
    distillation_coefficient: float = 0.3
    max_train_batches: int = 5
    warmup_rounds: int = 4
    window_min_rounds: int = 3
    background_concurrency: int = 4
    admission_initial_gain: float = 0.01
    admission_final_gain: float = 0.05
    initial_knowledge_path: str | None = None

    def __post_init__(self):
        super(SpliceAsyncTrainingConfig, self).__post_init__()
        if self.window_min_rounds < 3 or self.background_concurrency < 1:
            raise ValueError(
                "background windows require >=3 complete rounds and positive concurrency"
            )


class SpliceAsyncTraining(SpliceContrastiveTraining):
    replay_merged_knowledge = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.background = None

    def validate_execution_window(self):
        # An explicit pilot can stop at a sealed complete boundary while retaining
        # the original task budget. Resume from that bundle, including the saved
        # asynchronous generation/window, rather than the later live directory.
        if self.config.checkpoint_interval < 1:
            raise ValueError(
                "asynchronous execution windows require recovery checkpoints"
            )

    def _run(self, *, initial):
        if self.config.initial_knowledge_path:
            self.prepared_phase = {
                "positive": Path(self.config.initial_knowledge_path).read_text(),
                "negative": {"content": "", "reason": "given_positive_doc"},
                "policy_version": initial.model.version,
                "cursor": 0,
            }
        try:
            return super()._run(initial=initial)
        except Exception:
            if self.background is not None:
                self.background.stop()
            # An ordinary protocol failure must not cancel an already sealed
            # native checkpoint when the session subsequently closes.
            flush = getattr(self.method.session, "flush_checkpoint_backups", None)
            if flush is not None:
                try:
                    flush()
                except Exception as exc:
                    self.store.write_json(
                        "training/recovery/failure_flush_error.json",
                        {"type": type(exc).__name__, "error": str(exc)},
                    )
            raise
        finally:
            if self.background is not None:
                self.background.stop()

    def ensure_background(self, state, progress):
        if self.background is not None:
            self.background.check()
            return
        saved = progress.get("async")
        if saved is None:
            saved = {
                "best": to_primitive(state),
                "best_score": to_primitive(
                    self.evaluate_knowledge(state, progress["train_batches"])
                ),
                "mature": None,
                "rejected_roots": [],
                "publications": [],
                "window": None,
                "next_round": progress["evolve_rounds"] + 1,
                "generation": 0,
                "reset_requested": None,
            }
            if progress.get("bootstrap_complete"):
                saved["rejected_roots"] = list(
                    progress.get("bootstrap_rejected_roots", [])
                )
                saved["mature"] = {
                    "best": saved["best"],
                    "best_score": saved["best_score"],
                    "rejected_roots": list(saved["rejected_roots"]),
                    "round": progress["evolve_rounds"],
                    "generation": 0,
                }
        self.background = ContinuousEvolution(self, saved)
        self.background.start()
        progress["async"] = self.background.snapshot()

    def publish_training_experience(self, parent, batch, students, reward_gate, root):
        reference = self.store.write_json(
            f"background/experience/{root.rsplit('/', 1)[-1]}.json",
            {
                "parent": parent,
                "batch": batch,
                "episodes": students,
                "reward_gate": reward_gate,
                "root": root,
                "timing": "rollout_complete_before_policy_update",
            },
        )
        self.background.publish(reference)

    def prepare_training(self, state, progress):
        self.ensure_background(state, progress)
        root = f"phases/phase_{progress['phase']:04d}"
        self.store.ensure_json(f"{root}/initial_state.json", state)
        self.store.ensure_json(f"{root}/initial_progress.json", progress)
        negative_ref = f"{root}/negative/result.json"
        if not self.store.exists(negative_ref):
            roots = progress.get("admitted_rejections", [])
            if content(state) and self.config.use_negative_doc and roots:
                collect_recent_negative(
                    self, roots=roots, destination=f"{root}/negative"
                )
            else:
                self.store.write_json(
                    negative_ref,
                    {"content": "", "reason": "no_recent_rejected_candidate"},
                )
        progress.update(
            stage="training",
            phase_scores=[],
            negative_ref=negative_ref,
            phase_had_knowledge=bool(content(state)),
            **{"async": self.background.snapshot()},
        )

    def training_batch(self, parent, progress):
        self.ensure_background(parent, progress)
        state, record, sampling = super().training_batch(parent, progress)
        if progress["stage"] == "evolve":
            progress["consecutive_bare_phases"] = (
                0
                if progress["phase_had_knowledge"]
                else progress.get("consecutive_bare_phases", 0) + 1
            )
        progress["async"] = self.background.snapshot()
        return state, record, sampling

    def collect_students(self, parent, progress, batch, step, root):
        parent, students = super().collect_students(parent, progress, batch, step, root)
        groups = defaultdict(list)
        for episode in students:
            groups[episode.task_id].append(episode.soft)
        constant = [
            task for task, rewards in groups.items() if min(rewards) == max(rewards)
        ]
        self.store.ensure_json(
            f"{root}/zero_variance.json",
            {
                "constant_tasks": constant,
                "task_count": len(groups),
                "fraction": len(constant) / len(groups),
                "scope": "full_G_soft_reward_including_bare_and_skill",
                "diagnostic_only": True,
            },
        )
        return parent, students

    def evolve_round(self, state, progress):
        if progress["train_batches"] == 0 and "async" not in progress:
            # Initial experience must be collected before any student rollout
            # exists. It follows the same complete-window and admission rules.
            state, sampling = super().evolve_round(state, progress)
            gate = self.store.read_json(
                f"evolve/round_{progress['evolve_rounds']:04d}/gate.json"
            )
            progress["bootstrap_rejected_roots"] = remember_rejection(
                progress.get("bootstrap_rejected_roots", []),
                f"evolve/round_{progress['evolve_rounds']:04d}",
                gate["status"],
            )
            progress["bootstrap_completed_rounds"] = progress.get(
                "bootstrap_completed_rounds", 0
            ) + (gate["status"] != "failed")
            if progress["bootstrap_completed_rounds"] < self.config.warmup_rounds:
                progress["stage"] = "evolve"
                return state, sampling
            progress["bootstrap_complete"] = True
            self.ensure_background(state, progress)
            state = self.select_mature(state, progress, final=False)
            progress.update(stage="prepare", **{"async": self.background.snapshot()})
            return state, sampling
        self.ensure_background(state, progress)
        state = self.select_mature(state, progress, final=False)
        progress.update(stage="prepare", **{"async": self.background.snapshot()})
        return state, None

    def start_evolve_phase(self, state, progress):
        # Bootstrap starts empty; its first admission is after the full window.
        return state

    def select_mature(
        self, state, progress, *, final, root=None, allow_reset=True, snapshot=None
    ):
        snapshot = self.background.snapshot() if snapshot is None else snapshot
        mature = snapshot["mature"]
        bare = empty_knowledge(state, progress["phase"])
        before = self.evaluate_knowledge(bare, progress["train_batches"])
        candidate, after, accepted = None, None, False
        fraction = progress["train_batches"] / self.config.training_batch_upper_bound(
            len(self.training_task_ids)
        )
        threshold = self.config.admission_initial_gain + fraction * (
            self.config.admission_final_gain - self.config.admission_initial_gain
        )
        if mature is not None:
            candidate = replace(
                state, skill=method_state_from_dict(mature["best"]).skill
            )
            if content(candidate):
                after = self.evaluate_knowledge(candidate, progress["train_batches"])
                accepted = (
                    after.hard > before.hard and after.soft - before.soft >= threshold
                )
        generation_current = True
        if allow_reset:
            generation_current = (
                self.background.request_reset(
                    not accepted
                    and progress.get("consecutive_bare_phases", 0) >= 2
                    and not final,
                    snapshot=snapshot,
                )
                is not False
            )
        accepted = accepted and generation_current
        roots = []
        if accepted:
            roots = list(snapshot["rejected_roots"])[-2:]
            progress["consecutive_bare_phases"] = 0
        progress["admitted_rejections"] = roots
        root = root or (
            "final/admission"
            if final
            else f"phases/phase_{progress['phase']:04d}/entry"
        )
        self.store.ensure_json(
            f"{root}.json",
            {
                "model": state.model,
                "bare_score": before,
                "candidate_score": after,
                "mature": mature,
                "accepted": accepted,
                "generation_current": generation_current,
                "progress_fraction": fraction,
                "required_soft_gain": threshold,
                "negative_source_roots": roots,
            },
        )
        return candidate if accepted else bare

    def finish_training(self, state, progress):
        if self.background is None:
            # A checkpoint at the full training budget skips the TRAIN loop.
            # Select its saved mature bank without starting another search.
            snapshot = deepcopy(progress["async"])
        else:
            self.background.check()
            self.background.stop()
            snapshot = self.background.snapshot()
        selected = self.select_mature(
            state, progress, final=True, snapshot=snapshot, allow_reset=False
        )
        progress["async"] = snapshot
        return selected
