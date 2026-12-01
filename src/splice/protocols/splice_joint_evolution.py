"""Shared train replays, shared-gain selection and cached-best validation."""

from __future__ import annotations

import math
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace

from ..core.models import Split, StepResult, UpdateResult
from ..core.serialization import (
    episode_result_from_dict,
    method_state_from_dict,
    to_primitive,
)
from ..methods.splice.document import files_from_skill
from ..methods.splice.editor import EditorBudgetExhausted
from ..methods.splice.evidence import MethodEvidence, training_evidence
from ..runtime.errors import DistillationContractError
from .common import (
    fixed_eval_batch,
    load_step_history,
    rollout_frozen_batch,
    scheduled_train_batch,
)
from .joint_selection import select_common_gain_tasks


@dataclass(frozen=True, slots=True)
class SpliceEvolutionConfig:
    train_batch_size: int = 12
    selection_size: int = 100
    max_concurrency: int = 32
    train_seed: int = 20260831
    selection_seed: int = 4001
    train_replicates: int = 1
    selection_replicates: int = 1
    train_schedule: str = "independent"
    branches: int = 3
    feedback_top_k: int = 2
    merged_replay: bool = False

    def __post_init__(self):
        sizes = (
            self.train_batch_size,
            self.selection_size,
            self.max_concurrency,
            self.train_replicates,
            self.selection_replicates,
            self.branches,
            self.feedback_top_k,
        )
        if any(type(v) is not int or v <= 0 for v in sizes):
            raise ValueError("SPLICE sizes must be positive integers")
        if self.branches < 2:
            raise ValueError("SPLICE requires at least two branches")
        if self.train_schedule not in {"independent", "disjoint", "epoch_shuffle"}:
            raise ValueError("unsupported SPLICE train schedule")
        if type(self.merged_replay) is not bool:
            raise ValueError("merged_replay must be a boolean")


@dataclass(frozen=True, slots=True)
class SpliceJointEvolutionConfig(SpliceEvolutionConfig):
    steps: int = 12
    candidate_replicates: int | None = None

    def __post_init__(self):
        SpliceEvolutionConfig.__post_init__(self)
        if type(self.steps) is not int or self.steps <= 0:
            raise ValueError("SPLICE steps must be a positive integer")
        if self.candidate_replicates is not None:
            if (
                type(self.candidate_replicates) is not int
                or self.candidate_replicates <= 0
            ):
                raise ValueError("candidate_replicates must be a positive integer")
            if self.train_replicates != 1:
                raise ValueError(
                    "separate candidate replay requires one source per task"
                )


class SpliceJointEvolution:
    replay_merged_knowledge = True

    def __init__(self, *, benchmark, method, store, config):
        self.benchmark, self.method, self.store, self.config = (
            benchmark,
            method,
            store,
            config,
        )

    def run(self, *, initial):
        self.active_stage = "initial"
        self.store.write_json("status.json", {"status": "running"})
        try:
            result = self._run(initial=initial)
        except Exception as exc:
            self.store.write_json(
                "status.json",
                {
                    "status": "failed",
                    "stage": self.active_stage,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            raise
        self.store.write_json(
            "status.json", {"status": "completed", "steps_completed": len(result[1])}
        )
        return result

    def _run(self, *, initial):
        self.store.ensure_json("initial/state.json", initial)
        self.store.ensure_json("initial/protocol.json", self.config)
        state, start = initial, 1
        best_validation_ref = None
        for step in range(1, self.config.steps + 1):
            ref = f"steps/step_{step:04d}/commit.json"
            if not self.store.exists(ref):
                break
            record = self.store.read_json(ref)
            state = method_state_from_dict(record["committed_state"])
            best_validation_ref = record["best_validation_ref"]
            start = step + 1
        history = load_step_history(self.store, start)
        for step in range(start, self.config.steps + 1):
            root = f"steps/step_{step:04d}"
            parent = state
            self.store.ensure_json(f"{root}/parent_state.json", parent)
            batch = scheduled_train_batch(
                self.benchmark,
                step=step,
                steps=self.config.steps,
                size=self.config.train_batch_size,
                seed=self.config.train_seed,
                replicate_count=self.config.train_replicates,
                schedule=self.config.train_schedule,
            )
            train, train_score = self.rollout(parent, batch, step, f"{root}/train")
            experiences = [
                self.benchmark.project_evidence(r)
                for r in train
                if r.valid_for_learning
            ]
            if len(experiences) != len(train):
                raise RuntimeError("SPLICE requires the complete valid learning batch")
            self.store.write_json(f"{root}/train/evidence.json", experiences)
            views = shared_views(experiences, n=self.config.branches)
            self.active_stage = f"{root}/knowledge_update"
            update, update_failure = self.update_or_keep_parent(
                parent=parent,
                batch=batch,
                train=train,
                experiences=experiences,
                views=views,
                step=step,
                root=root,
            )
            candidate = update.candidate
            if candidate.model != parent.model or candidate.method != parent.method:
                raise RuntimeError(
                    "external evolution changed model or method identity"
                )
            self.store.write_json(f"{root}/update.json", update)
            selection = fixed_eval_batch(
                self.benchmark,
                split=Split.SELECTION,
                size=self.config.selection_size,
                seed=self.config.selection_seed,
                replicate_count=self.config.selection_replicates,
            )
            parent_reused = best_validation_ref is not None
            parent_ref = (
                best_validation_ref if parent_reused else f"{root}/validation/parent"
            )
            if parent_reused:
                before, parent_score = self.reuse_validation(
                    parent, selection, step, f"{root}/validation/parent", parent_ref
                )
            else:
                before, parent_score = self.rollout(parent, selection, step, parent_ref)
            noop = update_failure is None and files_from_skill(
                parent.skill
            ) == files_from_skill(candidate.skill)
            if update_failure is not None:
                after, candidate_score = None, None
            elif noop:
                after, candidate_score = before, parent_score
                self.store.write_json(
                    f"{root}/validation/candidate/reuse.json",
                    {"reason": "identical_document", "source": parent_ref},
                )
            else:
                after, candidate_score = self.rollout(
                    candidate, selection, step, f"{root}/validation/candidate"
                )
            comparison = compare_results(before, after) if after is not None else {}
            accepted = (
                candidate_score is not None
                and not noop
                and candidate_score.hard > parent_score.hard
                and candidate_score.soft >= parent_score.soft
            )
            comparison.update(
                accepted=accepted,
                noop=noop,
                parent_score=parent_score,
                candidate_score=candidate_score,
                candidate_evaluated=not noop and update_failure is None,
                update_failed=update_failure is not None,
                validation_mode="cached_best_record",
                parent_reused=parent_reused,
                parent_results_ref=f"{parent_ref}/results.json",
                candidate_results_ref=(
                    None
                    if update_failure is not None
                    else f"{parent_ref if noop else root + '/validation/candidate'}/results.json"
                ),
            )
            self.store.write_json(f"{root}/validation/comparison.json", comparison)
            state = candidate if accepted else parent
            best_validation_ref = (
                f"{root}/validation/candidate" if accepted else parent_ref
            )
            status = (
                "update_failed_kept_parent"
                if update_failure is not None
                else "no_update"
                if noop
                else "completed"
                if accepted
                else "rejected"
            )
            record = StepResult(
                step=step,
                parent=parent,
                candidate=candidate,
                committed=state,
                train_score=train_score,
                parent_selection_score=parent_score,
                candidate_selection_score=candidate_score,
                accepted=accepted,
                update_details={**update.details, "status": status},
            )
            self.store.write_json(f"{root}/record.json", record)
            self.store.write_json(f"checkpoints/step_{step:04d}.json", state)
            self.store.write_json(
                f"{root}/commit.json",
                {
                    "step": step,
                    "accepted": accepted,
                    "committed_state": state,
                    "status": status,
                    "best_validation_ref": best_validation_ref,
                },
            )
            self.store.write_json(
                f"{root}/status.json", {"status": status, "stage": "committed"}
            )
            history.append(record)
        self.store.write_json(
            "final/evolution.json",
            {"final_state": state, "steps_completed": len(history)},
        )
        outcomes = {}
        for record in history:
            outcome = record.update_details["status"]
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
        self.store.write_json("final/update_outcomes.json", outcomes)
        self.method.updater.materialize(
            "final/knowledge", files_from_skill(state.skill)
        )
        return state, history

    def update_or_keep_parent(
        self, *, parent, batch, train, experiences, views, step, root
    ):
        """Consume one scheduled attempt on bounded model-output failure only.

        This boundary belongs to non-training evolution. Training retains its
        native failed-round handling through ``consistency_update``. Persist the
        outcome before Val/commit, so an interruption cannot spend the update
        budget again. Replay, scoring, transport and state errors remain fatal.
        """
        identity = to_primitive({"step": step, "parent": parent, "batch": batch})
        failure_ref = f"{root}/update_failure.json"
        model_stages = {
            f"joint/step_{step:04d}/branch_generation",
            f"joint/step_{step:04d}/consolidation",
        }
        if self.store.exists(failure_ref):
            failure = self.store.read_json(failure_ref)
            if (
                failure["schema"] != "splice.failed-update.v1"
                or failure["identity"] != identity
                or failure["stage"] not in model_stages
                or failure["status"] != "update_failed_kept_parent"
            ):
                raise RuntimeError("failed update identity or outcome changed")
        else:
            try:
                return self.consistency_update(
                    parent=parent,
                    batch=batch,
                    train=train,
                    experiences=experiences,
                    views=views,
                    step=step,
                    root=root,
                ), None
            except (DistillationContractError, EditorBudgetExhausted) as exc:
                if self.active_stage not in model_stages:
                    raise
                if to_primitive(parent) != identity["parent"]:
                    raise RuntimeError("model update mutated the parent state") from exc
                failure = {
                    "schema": "splice.failed-update.v1",
                    "identity": identity,
                    "stage": self.active_stage,
                    "status": "update_failed_kept_parent",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "candidate_generated": False,
                    "candidate_evaluated": False,
                }
                self.store.ensure_json(failure_ref, failure)
        return UpdateResult(
            candidate=parent,
            details={"update_failure": failure, "update_failure_ref": failure_ref},
        ), failure

    def consistency_update(
        self, *, parent, batch, train, experiences, views, step, root
    ):
        self.active_stage = f"joint/step_{step:04d}/branch_generation"
        generation, states = self.method.generate_branches(
            parent=parent, experiences=experiences, views=views, step=step
        )
        self.store.ensure_json(f"{root}/branch_generation.json", generation)
        candidate_replicates = getattr(self.config, "candidate_replicates", None)
        replay_batch = (
            batch
            if candidate_replicates is None
            else replace(batch, replicate_count=candidate_replicates)
        )
        results = self.replay_branches(states, replay_batch, step, f"{root}/replays")
        selection = select_common_gain_tasks(
            train,
            results,
            k=self.config.feedback_top_k,
            candidate_replicates=candidate_replicates,
        )
        # Full scalar matrix is an experiment record, never an analysis input.
        self.store.ensure_json(f"{root}/replays/selection.json", selection)
        pairs = selected_replay_pairs(
            train,
            results,
            selection,
            project=lambda row: (
                training_evidence(self.benchmark.project_evidence(row)).payload
            ),
        )
        self.active_stage = f"joint/step_{step:04d}/consolidation"
        update = self.method.finalize_replays(
            parent=parent,
            generation=generation,
            selection=selection,
            pairs=pairs,
            step=step,
        )
        self.replay_merged_candidate(
            candidate=update.candidate,
            batch=batch,
            train=train,
            selection=selection,
            step=step,
            root=root,
        )
        return update

    def replay_merged_candidate(
        self, *, candidate, batch, train, selection, step, root
    ):
        """Optional train-only diagnostic; never modifies the update or Val gate."""
        if not self.replay_merged_knowledge or not self.config.merged_replay:
            return
        selected_ids = tuple(item["task_id"] for item in selection["selected"])
        if selected_ids:
            merged_batch = replace(
                batch,
                task_ids=selected_ids,
                batch_id=f"{batch.batch_id}-merged-check",
            )
            merged, score = self.rollout(
                candidate, merged_batch, step, f"{root}/merged_replay"
            )
            before = [row for row in train if row.task_id in selected_ids]
            self.store.write_json(
                f"{root}/merged_replay/comparison.json",
                {
                    **compare_results(before, merged),
                    "score": score,
                    "purpose": "Selected train-task composition check; not an extra gate or heldout estimate",
                },
            )
        else:
            self.store.ensure_json(
                f"{root}/merged_replay/skipped.json",
                {"reason": "no_selected_tasks"},
            )

    def replay_branches(self, states, batch, step, root):
        """Replay frozen branches concurrently, keeping each branch's task limit."""
        self.active_stage = root
        results = {}
        with ThreadPoolExecutor(
            max_workers=len(states), thread_name_prefix="splice-branch-replay"
        ) as pool:
            futures = {
                pool.submit(
                    self._rollout, state, batch, step, f"{root}/{branch_id}"
                ): branch_id
                for branch_id, state in states.items()
            }
            for future in as_completed(futures):
                branch_id = futures[future]
                try:
                    results[branch_id], _ = future.result()
                except Exception:
                    self.active_stage = f"{root}/{branch_id}"
                    raise
        # Completion order must not change selection or the recorded branch order.
        return {branch_id: results[branch_id] for branch_id in states}

    def reuse_validation(self, state, batch, step, root, source):
        """Reuse a verified best record, keeping its original execution identity."""
        identity = self.store.read_json(f"{source}/identity.json")
        if identity["state"] != to_primitive(state) or identity[
            "batch"
        ] != to_primitive(batch):
            raise RuntimeError("cached best validation state or batch mismatch")
        results = [
            episode_result_from_dict(row)
            for row in self.store.read_json(f"{source}/results.json")
        ]
        score = self.benchmark.aggregate(results)
        self.store.ensure_json(
            f"{root}/identity.json", {"state": state, "batch": batch, "step": step}
        )
        self.store.write_json(
            f"{root}/reuse.json",
            {
                "reason": "accepted_best_record",
                "source": source,
                "source_step": identity["step"],
            },
        )
        self.store.write_json(f"{root}/score.json", score)
        return results, score

    def rollout(self, state, batch, step, root):
        self.active_stage = root
        return self._rollout(state, batch, step, root)

    def _rollout(self, state, batch, step, root):
        # Concurrent branches have separate artifacts; only their coordinator
        # updates active_stage so a failure cannot be attributed to another branch.
        self.store.ensure_json(
            f"{root}/identity.json", {"state": state, "batch": batch, "step": step}
        )
        if self.store.exists(f"{root}/results.json"):
            results = [
                episode_result_from_dict(r)
                for r in self.store.read_json(f"{root}/results.json")
            ]
            score = self.benchmark.aggregate(results)
        else:
            results, score = self.execute_rollout(state, batch, step, root)
            results = [
                replace(
                    row,
                    attempt_id=f"{self.store.root.name}/{root}/{row.task_id}/rep{row.replicate_index:02d}",
                    metadata={
                        **row.metadata,
                        "execution_identity": {
                            "run": self.store.root.name,
                            "stage": root,
                            "step": step,
                            "model_version": state.model.version,
                            "knowledge_version": state.skill.version
                            if state.skill
                            else None,
                            "task_id": row.task_id,
                            "replicate_index": row.replicate_index,
                            "source_attempt_id": row.attempt_id,
                        },
                    },
                )
                for row in results
            ]
            # Save all observed results; completeness and official validity are checked below.
            self.store.write_json(f"{root}/results.json", results)
        self.store.write_json(f"{root}/score.json", score)
        expected = {
            (task, rep)
            for task in batch.task_ids
            for rep in range(batch.replicate_count)
        }
        observed = {(r.task_id, r.replicate_index) for r in results}
        if any(not math.isfinite(value) for r in results for value in (r.hard, r.soft)):
            raise RuntimeError(f"non-finite rollout score: {root}")
        if (
            observed != expected
            or len(results) != len(expected)
            or any(not r.valid_for_scoring for r in results)
        ):
            raise RuntimeError(f"incomplete or invalid frozen rollout: {root}")
        if score.task_count != len(batch.task_ids) or score.attempt_count != len(
            expected
        ):
            raise RuntimeError(f"incomplete aggregate score: {root}")
        return results, score

    def execute_rollout(self, state, batch, step, root):
        return rollout_frozen_batch(
            benchmark=self.benchmark,
            method=self.method,
            state=state,
            batch=batch,
            step=step,
            output_dir=self.store.path(f"{root}/episodes"),
            max_concurrency=self.config.max_concurrency,
        )


def shared_views(experiences, *, n):
    ids = [r.attempt_id for r in experiences]
    if not ids or len(set(ids)) != len(ids) or n < 2:
        raise ValueError(
            "shared views require unique attempts and at least two branches"
        )
    return [
        {"branch_id": f"branch_{i + 1:02d}", "attempt_ids": list(ids)} for i in range(n)
    ]


def compare_results(before, after):
    a = {(r.task_id, r.replicate_index): r for r in before}
    b = {(r.task_id, r.replicate_index): r for r in after}
    if a.keys() != b.keys():
        raise ValueError("validation requires matching task and replicate IDs")
    pairs = [
        dict(
            task_id=k[0],
            replicate_index=k[1],
            before_hard=a[k].hard,
            after_hard=b[k].hard,
            hard_delta=b[k].hard - a[k].hard,
            soft_delta=b[k].soft - a[k].soft,
        )
        for k in sorted(a)
    ]
    return dict(
        pairs=pairs,
        gains=sum(p["hard_delta"] > 0 for p in pairs),
        regressions=sum(p["hard_delta"] < 0 for p in pairs),
    )


def selected_replay_pairs(train, results, selection, *, project):
    indexed = {
        "baseline": {(r.task_id, r.replicate_index): r for r in train},
        **{
            name: {(r.task_id, r.replicate_index): r for r in rows}
            for name, rows in results.items()
        },
    }
    pairs = []
    for item in selection["selected"]:
        task_id = item["task_id"]
        keys = [(task_id, rep) for rep in item["replicate_indices"]]
        supporting = [
            r for r in item["branches"] if r["delta"] * selection["direction"] > 0
        ]
        pairs.append(
            MethodEvidence(
                attempt_id=f"task-{task_id}",
                adapter="splice.selected-replay-task.v2",
                payload={
                    "task_id": task_id,
                    "selection": {**item, "branches": supporting},
                    "baseline": [project(indexed["baseline"][key]) for key in keys],
                    "branches": [
                        {
                            "branch_id": row["branch_id"],
                            "rollouts": [
                                project(indexed[row["branch_id"]][(task_id, rep)])
                                for rep in row.get(
                                    "replicate_indices", item["replicate_indices"]
                                )
                            ],
                        }
                        for row in supporting
                    ],
                },
            )
        )
    return pairs
