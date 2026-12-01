"""No-update evaluation protocol."""

from __future__ import annotations

from dataclasses import dataclass

from ..artifacts import ArtifactStore
from ..benchmarks.base import Benchmark
from ..core.models import AggregateScore, MethodState, Split
from ..methods.base import Method
from .common import fixed_eval_batch, rollout_frozen_batch


@dataclass(frozen=True, slots=True)
class StaticEvaluation:
    benchmark: Benchmark
    method: Method
    store: ArtifactStore

    def run(
        self,
        *,
        state: MethodState,
        split: Split = Split.TEST,
        size: int = 0,
        seed: int = 4001,
        replicate_count: int = 1,
        max_concurrency: int = 1,
    ) -> AggregateScore:
        batch = fixed_eval_batch(
            self.benchmark,
            split=split,
            size=size,
            seed=seed,
            replicate_count=replicate_count,
        )
        output_dir = self.store.path(f"final/{split.value}/episodes")
        output_dir.mkdir(parents=True, exist_ok=True)
        results, score = rollout_frozen_batch(
            benchmark=self.benchmark,
            method=self.method,
            state=state,
            batch=batch,
            step=0,
            output_dir=output_dir,
            max_concurrency=max_concurrency,
        )
        self.store.write_json(
            f"final/{split.value}/batch.json",
            batch,
        )
        self.store.write_json(
            f"final/{split.value}/results.json",
            results,
        )
        self.store.write_json(
            f"final/{split.value}/score.json",
            score,
        )
        return score
