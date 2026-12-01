"""Benchmark contracts and shared JSON split support."""

from __future__ import annotations

import json
import os
import random
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from ..core.evidence import (
    infer_final_action,
    observable_feedback,
    protected_target,
)
from ..core.models import (
    AgentContext,
    AggregateScore,
    BatchSpec,
    EpisodeResult,
    EvidenceRecord,
    MethodState,
    Split,
    TaskSpec,
)
from ..core.rollouts import RolloutPlan, RolloutSpec, attempt_scope


class EpisodeExecutor(Protocol):
    def execute(
        self,
        *,
        benchmark: str,
        task: TaskSpec,
        context: AgentContext,
        state: MethodState,
        step: int,
        replicate_index: int,
        attempt_id: str,
        output_dir: Path,
    ) -> EpisodeResult: ...


class Benchmark(ABC):
    name: str

    def knowledge_generation_guidance(self) -> str:
        """Public task guidance for knowledge generation, without references."""
        return ""

    def public_action_vocabulary(self) -> dict:
        """Public creator context; never contains tasks or verifier internals."""
        return {"text": "", "single_turn": False}

    def rollout_plan(
        self,
        plan: RolloutPlan,
        *,
        state: MethodState,
        output_dir: Path,
        max_concurrency: int = 1,
    ) -> list[EpisodeResult]:
        raise NotImplementedError(
            f"{self.name} does not support explicit attempt plans"
        )

    @abstractmethod
    def load_tasks(self, split: Split) -> list[TaskSpec]:
        raise NotImplementedError

    def build_batch(
        self,
        split: Split,
        *,
        size: int,
        seed: int,
        replicate_count: int = 1,
    ) -> BatchSpec:
        tasks = list(self.load_tasks(split))
        random.Random(seed).shuffle(tasks)
        if size:
            tasks = tasks[:size]
        return BatchSpec(
            batch_id=(f"{self.name}-{split.value}-seed{seed}-n{len(tasks)}"),
            split=split,
            task_ids=tuple(task.task_id for task in tasks),
            seed=seed,
            replicate_count=replicate_count,
        )

    @abstractmethod
    def rollout(
        self,
        batch: BatchSpec,
        *,
        contexts: dict[str, AgentContext],
        state: MethodState,
        step: int,
        output_dir: Path,
        max_concurrency: int = 1,
    ) -> list[EpisodeResult]:
        raise NotImplementedError

    def public_task_for_evidence(self, task: TaskSpec, result: EpisodeResult) -> dict:
        """Public task description for post-rollout learning, not actor input."""
        return dict(task.public_payload)

    def project_evidence(
        self,
        result: EpisodeResult,
    ) -> EvidenceRecord:
        tasks = {task.task_id: task for task in self.load_tasks(result.split)}
        task = tasks[result.task_id]
        final_action = (
            result.final_observable_action
            if result.final_observable_action is not None
            else infer_final_action(result.trajectory, result.feedback)
        )
        target_diff = (
            result.protected_target_diff
            if result.protected_target_diff is not None
            else protected_target(
                task.private_payload,
                final_action=final_action,
            )
        )
        return EvidenceRecord(
            attempt_id=result.attempt_id,
            task_id=result.task_id,
            task_type=task.task_type,
            benchmark=self.name,
            split=result.split,
            step=result.step,
            replicate_index=result.replicate_index,
            public_task=self.public_task_for_evidence(task, result),
            agent_context=dict(result.agent_context),
            observable_trajectory=result.trajectory,
            final_observable_action=final_action,
            execution_feedback=(
                observable_feedback(result.feedback)
                if result.feedback is not None and result.split is Split.TRAIN
                else None
            ),
            protected_target_diff=(
                target_diff if result.split is Split.TRAIN else None
            ),
            outcome={
                "success": result.hard >= 1.0,
                "hard": result.hard,
                "soft": result.soft,
                "reward": result.soft,
                "valid_for_scoring": result.valid_for_scoring,
                "valid_for_learning": result.valid_for_learning,
            },
            method_trace=dict(result.metadata.get("method_tool_trace", {})),
            artifact_refs=result.artifact_refs,
            metadata=dict(result.metadata),
        )

    def aggregate(
        self,
        results: list[EpisodeResult],
    ) -> AggregateScore:
        valid = [result for result in results if result.valid_for_scoring]
        grouped: dict[str, list[EpisodeResult]] = {}
        for result in valid:
            grouped.setdefault(result.task_id, []).append(result)
        task_scores = {
            task_id: {
                "hard": sum(row.hard for row in rows) / len(rows),
                "soft": sum(row.soft for row in rows) / len(rows),
            }
            for task_id, rows in grouped.items()
        }
        count = len(task_scores)
        return AggregateScore(
            hard=(
                sum(row["hard"] for row in task_scores.values()) / count
                if count
                else 0.0
            ),
            soft=(
                sum(row["soft"] for row in task_scores.values()) / count
                if count
                else 0.0
            ),
            task_count=count,
            attempt_count=len(valid),
            task_scores=task_scores,
        )


class JsonSplitBenchmark(Benchmark):
    private_keys = frozenset(
        {
            "answer",
            "answers",
            "expected",
            "gold",
            "golden",
            "ground_truth",
            "reference",
            "test_patch",
        }
    )

    def __init__(
        self,
        *,
        split_root: str | Path,
        data_root: str | Path | None = None,
        executor: EpisodeExecutor | None = None,
    ) -> None:
        self.split_root = Path(split_root).expanduser().resolve()
        self.data_root = (
            Path(data_root).expanduser().resolve() if data_root is not None else None
        )
        self.executor = executor
        self._cache: dict[Split, list[TaskSpec]] = {}

    def _split_candidates(self, split: Split) -> tuple[str, ...]:
        if split is Split.SELECTION:
            return ("selection", "val", "validation", "valid")
        return (split.value,)

    def _split_file(self, split: Split) -> Path:
        for name in self._split_candidates(split):
            for candidate in (
                self.split_root / name / "items.json",
                self.split_root / f"{name}.json",
            ):
                if candidate.is_file():
                    return candidate
        raise FileNotFoundError(f"no {split.value} split under {self.split_root}")

    def normalize_item(
        self,
        raw: dict[str, object],
        *,
        split: Split,
    ) -> TaskSpec:
        task_id = str(
            raw.get("id")
            or raw.get("uid")
            or raw.get("task_id")
            or raw.get("instance_id")
            or ""
        ).strip()
        if not task_id:
            raise ValueError(f"{self.name} item has no task identity")
        private = {
            key: value
            for key, value in raw.items()
            if key.casefold() in self.private_keys
        }
        public = {
            key: value
            for key, value in raw.items()
            if key.casefold() not in self.private_keys
        }
        task_type = str(
            raw.get("task_type")
            or raw.get("category")
            or raw.get("difficulty")
            or "default"
        )
        revision = str(raw.get("revision") or "v1")
        return TaskSpec(
            task_id=task_id,
            split=split,
            revision=revision,
            task_type=task_type,
            public_payload=public,
            private_payload=private,
        )

    def load_tasks(self, split: Split) -> list[TaskSpec]:
        if split not in self._cache:
            payload = json.loads(self._split_file(split).read_text(encoding="utf-8"))
            if not isinstance(payload, list):
                raise ValueError(f"{self.name} split must contain a JSON array")
            self._cache[split] = [
                self.normalize_item(dict(item), split=split) for item in payload
            ]
        return list(self._cache[split])

    def rollout(
        self,
        batch: BatchSpec,
        *,
        contexts: dict[str, AgentContext],
        state: MethodState,
        step: int,
        output_dir: Path,
        max_concurrency: int = 1,
    ) -> list[EpisodeResult]:
        attempts = []
        for task_id in batch.task_ids:
            context = contexts[task_id]
            for replicate_index in range(batch.replicate_count):
                attempt_id = (
                    f"step{step:04d}-{batch.split.value}-"
                    f"{task_id}-rep{replicate_index:02d}"
                )
                attempts.append(
                    RolloutSpec(
                        attempt_id=attempt_id,
                        task_id=task_id,
                        group_id=f"{batch.batch_id}-{task_id}",
                        replicate_index=replicate_index,
                        seed=batch.seed,
                        policy_version=state.model.version,
                        skill_version=state.skill.version if state.skill else None,
                        context=context,
                    )
                )
        if not attempts:
            return []
        return self.rollout_plan(
            RolloutPlan(batch.batch_id, batch.split, step, tuple(attempts)),
            state=state,
            output_dir=output_dir,
            max_concurrency=max_concurrency,
        )

    def rollout_plan(
        self,
        plan: RolloutPlan,
        *,
        state: MethodState,
        output_dir: Path,
        max_concurrency: int = 1,
    ) -> list[EpisodeResult]:
        if self.executor is None:
            raise RuntimeError(f"{self.name} requires a benchmark episode executor")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")
        if any(row.policy_version != state.model.version for row in plan.attempts):
            raise ValueError("attempt plan differs from the frozen policy state")
        tasks = {task.task_id: task for task in self.load_tasks(plan.split)}
        attempts = plan.attempts
        results: list[EpisodeResult | None] = [None] * len(attempts)

        def execute(index: int) -> tuple[int, EpisodeResult]:
            attempt = attempts[index]
            task = tasks[attempt.task_id]
            context, attempt_id = attempt.context, attempt.attempt_id
            identity = {
                "group_id": attempt.group_id,
                "policy_version": attempt.policy_version,
                "skill_version": attempt.skill_version,
                "seed": attempt.seed,
            }
            cached = _load_episode_result(output_dir, attempt_id)
            retry_invalid = os.environ.get(
                "SPLICE_RETRY_INVALID_EPISODES", ""
            ).strip().casefold() in {"1", "true", "yes", "on"}
            if cached is not None and not (
                retry_invalid and not cached.valid_for_scoring
            ):
                if cached.metadata.get("rollout_identity") != identity:
                    raise ValueError(
                        "cached episode belongs to a different attempt plan"
                    )
                return index, cached
            execution_revision = 1
            if cached is not None:
                execution_revision = (
                    int(
                        cached.metadata.get("execution_source", {}).get(
                            "execution_revision", 1
                        )
                    )
                    + 1
                )
                previous_dir = output_dir / attempt_id
                preserved_dir = (
                    output_dir / f"{attempt_id}.execution-r{execution_revision - 1:04d}"
                )
                if previous_dir.exists():
                    previous_dir.rename(preserved_dir)
            if context.tools is not None:
                context = replace(context, tools=context.tools.fork())
            if context.turn_provider is not None:
                context = replace(context, turn_provider=context.turn_provider.fork())
            with attempt_scope(replace(attempt, context=context)) as execution:
                result = self.executor.execute(
                    benchmark=self.name,
                    task=task,
                    context=context,
                    state=state,
                    step=plan.step,
                    replicate_index=attempt.replicate_index,
                    attempt_id=attempt_id,
                    output_dir=output_dir,
                )
            result = replace(
                result,
                metadata={
                    **result.metadata,
                    "rollout_identity": identity,
                    "execution_source": {
                        "origin_output_dir": str(output_dir.resolve()),
                        "execution_revision": execution_revision,
                    },
                    "policy_turn_refs": list(execution.model_call_refs),
                    "turn_context_trace": context.turn_provider.trace()
                    if context.turn_provider
                    else [],
                },
                agent_context={
                    "method": {
                        "name": state.method,
                        "system": context.system,
                        "skill": context.skill,
                        "retrieval": context.retrieval,
                        "metadata": dict(context.metadata),
                    },
                    "model": {
                        "version": state.model.version,
                        "checkpoint_ref": state.model.checkpoint_ref,
                        "metadata": dict(state.model.metadata),
                    },
                    **result.agent_context,
                },
            )
            if context.tools is not None:
                result = replace(
                    result,
                    metadata={
                        **result.metadata,
                        "method_tool_trace": {
                            context.tools.namespace: context.tools.trace()
                        },
                    },
                )
            if result.attempt_id != attempt_id:
                raise RuntimeError(
                    f"executor returned attempt {result.attempt_id!r}, "
                    f"expected {attempt_id!r}"
                )
            _write_episode_result(output_dir, result)
            return index, result

        if max_concurrency == 1 or len(attempts) <= 1:
            for index in range(len(attempts)):
                position, result = execute(index)
                results[position] = result
        else:
            with ThreadPoolExecutor(
                max_workers=min(max_concurrency, len(attempts)),
                thread_name_prefix=f"splice-{self.name}",
            ) as pool:
                futures = {
                    pool.submit(execute, index): index for index in range(len(attempts))
                }
                for future in as_completed(futures):
                    position, result = future.result()
                    results[position] = result
        if any(result is None for result in results):
            raise RuntimeError("benchmark rollout lost an episode result")
        return [result for result in results if result is not None]


def _episode_result_path(output_dir: Path, attempt_id: str) -> Path:
    return output_dir / attempt_id / "episode_result.json"


def _write_episode_result(
    output_dir: Path,
    result: EpisodeResult,
) -> None:
    path = _episode_result_path(output_dir, result.attempt_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{id(result)}")
    temporary.write_text(
        json.dumps(
            {
                "attempt_id": result.attempt_id,
                "task_id": result.task_id,
                "split": result.split.value,
                "step": result.step,
                "replicate_index": result.replicate_index,
                "hard": result.hard,
                "soft": result.soft,
                "valid_for_scoring": result.valid_for_scoring,
                "valid_for_learning": result.valid_for_learning,
                "trajectory": list(result.trajectory),
                "feedback": result.feedback,
                "artifact_refs": list(result.artifact_refs),
                "metadata": result.metadata,
                "agent_context": result.agent_context,
                "final_observable_action": (result.final_observable_action),
                "protected_target_diff": (result.protected_target_diff),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _load_episode_result(
    output_dir: Path,
    attempt_id: str,
) -> EpisodeResult | None:
    path = _episode_result_path(output_dir, attempt_id)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("attempt_id") != attempt_id:
        raise RuntimeError(f"cached episode identity mismatch at {path}")
    return EpisodeResult(
        attempt_id=str(payload["attempt_id"]),
        task_id=str(payload["task_id"]),
        split=Split(str(payload["split"])),
        step=int(payload["step"]),
        replicate_index=int(payload["replicate_index"]),
        hard=float(payload["hard"]),
        soft=float(payload["soft"]),
        valid_for_scoring=bool(payload["valid_for_scoring"]),
        valid_for_learning=bool(payload["valid_for_learning"]),
        trajectory=tuple(dict(row) for row in payload.get("trajectory", [])),
        feedback=(
            dict(payload["feedback"]) if payload.get("feedback") is not None else None
        ),
        artifact_refs=tuple(str(row) for row in payload.get("artifact_refs", [])),
        metadata=dict(payload.get("metadata") or {}),
        agent_context=dict(payload.get("agent_context") or {}),
        final_observable_action=payload.get("final_observable_action"),
        protected_target_diff=payload.get("protected_target_diff"),
    )
