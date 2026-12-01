"""Shared protocol helpers."""

from __future__ import annotations

import math
import random
from dataclasses import replace
from pathlib import Path

from ..artifacts import ArtifactStore
from ..benchmarks.base import Benchmark
from ..core.models import (
    AgentContext,
    AggregateScore,
    BatchSpec,
    EpisodeResult,
    MethodState,
    Split,
    StepResult,
)
from ..core.serialization import step_result_from_dict, to_primitive
from ..methods.base import Method


def load_step_history(
    store: ArtifactStore, next_step: int, *, record_name: str = "record.json"
) -> list[StepResult]:
    """Restore every committed record before continuing or reporting a run."""
    return [
        step_result_from_dict(store.read_json(f"steps/step_{step:04d}/{record_name}"))
        for step in range(1, next_step)
    ]


def rollout_frozen_batch(
    *,
    benchmark: Benchmark,
    method: Method,
    state: MethodState,
    batch: BatchSpec,
    step: int,
    output_dir: Path,
    max_concurrency: int = 1,
) -> tuple[list[EpisodeResult], AggregateScore]:
    tasks = {task.task_id: task for task in benchmark.load_tasks(batch.split)}
    contexts: dict[str, AgentContext] = {}
    for task_id in batch.task_ids:
        context = method.prepare_context(tasks[task_id], state)
        contexts[task_id] = replace(
            context,
            metadata={
                **context.metadata,
                "rollout_seed": batch.seed,
            },
        )
    return rollout_prepared_batch(
        benchmark=benchmark,
        state=state,
        batch=batch,
        contexts=contexts,
        step=step,
        output_dir=output_dir,
        max_concurrency=max_concurrency,
    )


def rollout_prepared_batch(
    *,
    benchmark: Benchmark,
    state: MethodState,
    batch: BatchSpec,
    contexts: dict[str, AgentContext],
    step: int,
    output_dir: Path,
    max_concurrency: int = 1,
) -> tuple[list[EpisodeResult], AggregateScore]:
    """Roll out a frozen state with caller-prepared per-task contexts."""

    expected = set(batch.task_ids)
    missing_contexts = expected - set(contexts)
    if missing_contexts:
        raise ValueError(
            "prepared rollout lacks contexts for tasks: "
            + ", ".join(sorted(missing_contexts))
        )
    before = to_primitive(state)
    results = benchmark.rollout(
        batch,
        contexts=contexts,
        state=state,
        step=step,
        output_dir=output_dir,
        max_concurrency=max_concurrency,
    )
    results = [
        replace(
            result,
            agent_context={
                "method": {
                    "name": state.method,
                    "system": contexts[result.task_id].system,
                    "skill": contexts[result.task_id].skill,
                    "retrieval": contexts[result.task_id].retrieval,
                    "metadata": dict(contexts[result.task_id].metadata),
                },
                "model": {
                    "version": state.model.version,
                    "checkpoint_ref": state.model.checkpoint_ref,
                    "metadata": dict(state.model.metadata),
                },
                **dict(result.agent_context),
            },
        )
        for result in results
    ]
    if to_primitive(state) != before:
        raise RuntimeError("method state mutated during a frozen batch rollout")
    observed = {result.task_id for result in results}
    missing = set(batch.task_ids) - observed
    if missing:
        raise RuntimeError(
            "benchmark rollout omitted tasks: " + ", ".join(sorted(missing))
        )
    return results, benchmark.aggregate(results)


def fixed_eval_batch(
    benchmark: Benchmark,
    *,
    split: Split,
    size: int,
    seed: int,
    replicate_count: int,
) -> BatchSpec:
    return benchmark.build_batch(
        split,
        size=size,
        seed=seed,
        replicate_count=replicate_count,
    )


def scheduled_train_batch(
    benchmark: Benchmark,
    *,
    step: int,
    steps: int,
    size: int,
    seed: int,
    replicate_count: int,
    schedule: str,
) -> BatchSpec:
    if schedule == "independent":
        return benchmark.build_batch(
            Split.TRAIN,
            size=size,
            seed=seed + step - 1,
            replicate_count=replicate_count,
        )
    if schedule == "epoch_shuffle":
        return epoch_train_batch(
            benchmark.name,
            [task.task_id for task in benchmark.load_tasks(Split.TRAIN)],
            step=step,
            size=size,
            seed=seed,
            replicate_count=replicate_count,
        )
    if schedule != "disjoint":
        raise ValueError(f"unsupported train schedule: {schedule}")
    tasks = list(benchmark.load_tasks(Split.TRAIN))
    required = steps * size
    if required > len(tasks):
        raise ValueError(
            "disjoint train schedule requires "
            f"{required} tasks, but only {len(tasks)} are available"
        )
    random.Random(seed).shuffle(tasks)
    start = (step - 1) * size
    selected = tasks[start : start + size]
    return BatchSpec(
        batch_id=(
            f"{benchmark.name}-train-disjoint-seed{seed}-"
            f"step{step:04d}-n{len(selected)}"
        ),
        split=Split.TRAIN,
        task_ids=tuple(task.task_id for task in selected),
        seed=seed,
        replicate_count=replicate_count,
    )


def epoch_train_batch(
    benchmark_name: str,
    task_ids: list[str],
    *,
    step: int,
    size: int,
    seed: int,
    replicate_count: int,
) -> BatchSpec:
    """Share epoch order and keep incomplete tails, including policy partitions."""
    if not task_ids or min(step, size, replicate_count) <= 0:
        raise ValueError("epoch shuffle requires tasks and positive batch settings")
    ids = list(task_ids)
    epoch, offset = divmod(step - 1, math.ceil(len(ids) / size))
    epoch += 1
    random.Random(seed + epoch * 1000).shuffle(ids)
    selected = ids[offset * size : (offset + 1) * size]
    batch_seed = seed + epoch * 1000 + offset + 1
    return BatchSpec(
        batch_id=(
            f"{benchmark_name}-train-epoch-shuffle-"
            f"seed{batch_seed}-epoch{epoch:04d}-"
            f"batch{offset + 1:04d}-n{len(selected)}"
        ),
        split=Split.TRAIN,
        task_ids=tuple(selected),
        seed=batch_seed,
        replicate_count=replicate_count,
    )
