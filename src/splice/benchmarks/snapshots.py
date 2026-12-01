"""Freeze task lists for adapters that do not use JsonSplitBenchmark files."""

import json
from pathlib import Path

from ..core.models import Split, TaskSpec


def bind_task_snapshot(benchmark, root):
    """Keep adapter execution/scoring while all load_tasks calls use saved tasks.

    Custom Benchmark implementations must obtain their task lists through
    load_tasks, including within their rollout and evidence methods.
    """
    root = Path(root)
    cache = {}

    def load_tasks(split):
        split = Split(split)
        if split not in cache:
            rows = json.loads((root / split.value / "items.json").read_text())
            tasks = [TaskSpec(**{**row, "split": Split(row["split"])}) for row in rows]
            if any(task.split != split for task in tasks):
                raise ValueError("frozen task belongs to a different split")
            cache[split] = tasks
        return list(cache[split])

    benchmark.load_tasks = load_tasks
