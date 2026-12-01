"""Select task-level replay gains and regressions without an LLM judge."""

from __future__ import annotations

import math
from collections import defaultdict


def index_results(rows):
    values = {(r.task_id, r.replicate_index): r for r in rows}
    if len(values) != len(rows):
        raise ValueError("duplicate task/replicate replay result")
    if any(
        not r.valid_for_scoring
        or not r.valid_for_learning
        or not math.isfinite(r.hard)
        or (r.soft is not None and not math.isfinite(r.soft))
        for r in rows
    ):
        raise ValueError("top-k requires valid finite learning results")
    return values


def select_common_gain_tasks(
    baseline, branches, *, k, direction=1, candidate_replicates=None
):
    """Rank strict-majority shared gains; direction=-1 selects shared regressions."""
    if direction not in (-1, 1):
        raise ValueError("direction must be +1 or -1")
    if k <= 0 or not baseline or len(branches) < 2:
        raise ValueError("selection requires positive k, baseline, and branches")
    before = index_results(baseline)
    after = {name: index_results(rows) for name, rows in branches.items()}
    if candidate_replicates is None:
        if any(rows.keys() != before.keys() for rows in after.values()):
            raise ValueError("replays require matching task and replicate IDs")
    else:
        if type(candidate_replicates) is not int or candidate_replicates <= 0:
            raise ValueError("candidate_replicates must be a positive integer")
        if any(rep != 0 for _, rep in before):
            raise ValueError("separate candidate replay requires one source per task")
        expected = {
            (task, rep) for task, _ in before for rep in range(candidate_replicates)
        }
        if any(rows.keys() != expected for rows in after.values()):
            raise ValueError(
                "candidate replays require complete task and replicate IDs"
            )
    metric = (
        "soft"
        if all(
            row.soft is not None
            for indexed in [before, *after.values()]
            for row in indexed.values()
        )
        else "hard"
    )
    tasks = defaultdict(list)
    for key in sorted(before):
        tasks[key[0]].append(key)

    def mean(rows, keys, field):
        values = [getattr(rows[key], field) for key in keys]
        return None if None in values else math.fsum(values) / len(values)

    def clean_delta(value):
        return 0.0 if math.isclose(value, 0.0, abs_tol=1e-12) else value

    matrix = []
    for task, keys in tasks.items():
        original = {field: mean(before, keys, field) for field in ("hard", "soft")}
        results = []
        for name, rows in sorted(after.items()):
            replay_keys = (
                keys
                if candidate_replicates is None
                else [(task, rep) for rep in range(candidate_replicates)]
            )
            scores = {
                field: mean(rows, replay_keys, field) for field in ("hard", "soft")
            }
            delta = clean_delta(
                scores[metric] - original[metric]
                if candidate_replicates is not None and candidate_replicates > 1
                else math.fsum(
                    getattr(rows[key], metric) - getattr(before[key], metric)
                    for key in keys
                )
                / len(keys)
            )
            results.append(
                dict(
                    branch_id=name,
                    **scores,
                    score=scores[metric],
                    delta=delta,
                    **(
                        {"replicate_indices": [key[1] for key in replay_keys]}
                        if candidate_replicates is not None and candidate_replicates > 1
                        else {}
                    ),
                )
            )
        deltas = [direction * r["delta"] for r in results]
        common_gain = clean_delta(
            math.fsum(min(a, b) for i, a in enumerate(deltas) for b in deltas[i + 1 :])
            / math.comb(len(deltas), 2)
        )
        matrix.append(
            dict(
                task_id=task,
                replicate_indices=[key[1] for key in keys],
                baseline={**original, "score": original[metric]},
                mean_delta=clean_delta(
                    math.fsum(r["delta"] for r in results) / len(results)
                ),
                improvement_branches=sum(r["delta"] > 0 for r in results),
                supporting_branches=sum(d > 0 for d in deltas),
                common_gain=common_gain,
                branches=results,
            )
        )
    return dict(
        ranking="majority-pairwise-common-gain, task-id.v1",
        direction=direction,
        score_metric=metric,
        k=k,
        task_count=len(tasks),
        branch_count=len(after),
        matrix=matrix,
        selected=sorted(
            (
                row
                for row in matrix
                if row["common_gain"] > 0
                and row["supporting_branches"] * 2 > len(after)
            ),
            key=lambda row: (-row["common_gain"], row["task_id"]),
        )[:k],
    )
