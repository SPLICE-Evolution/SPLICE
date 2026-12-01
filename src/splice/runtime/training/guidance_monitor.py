"""Raw best/empty disagreement and descriptive reward/guidance statistics."""

import math


def _mean(values):
    return math.fsum(values) / len(values)


def _covariance(left, right):
    a, b = _mean(left), _mean(right)
    return _mean([(x - a) * (y - b) for x, y in zip(left, right, strict=True)])


def guidance_statistics(batch, guidance):
    """Balance episodes within tasks, then tasks within the captured batch.

    Unclipped best/empty D is recorded as a diagnostic.
    Reward-probe training retains D as a diagnostic, independently of the mask.
    Clipped guidance and signed reward covariance remain descriptive diagnostics.
    None of these statistics proves causal gain or knowledge internalization.
    """
    samples = {}
    for sample in guidance["samples"]:
        key = sample["attempt_id"], sample["turn"]
        if key in samples:
            raise ValueError("duplicate teacher sample in guidance monitor")
        samples[key] = sample
    episodes, used = {}, set()
    for episode in batch.rollouts:
        totals = {name: 0.0 for name in ("signal", "best", "negative", "abs", "D")}
        count = 0
        for turn_index, turn in enumerate(episode.turns):
            key = episode.attempt_id, turn_index
            row = samples[key]
            used.add(key)
            if tuple(row["output_ids"]) != turn.output_ids:
                raise ValueError(
                    "monitor token IDs differ from captured student tokens"
                )
            reference = row["empty_student_logprobs"]
            if reference is None and row.get("scoring_status") == "skipped":
                reference = turn.output_logprobs
            best = row["best_logprobs"]
            negative = row["worst_logprobs"]
            best = reference if best is None else best
            negative = reference if negative is None else negative
            for mask, signal, positive, bad, old in zip(
                turn.loss_mask,
                row["signal"],
                best,
                negative,
                reference,
                strict=True,
            ):
                if not all(math.isfinite(v) for v in (signal, positive, bad, old)):
                    raise ValueError("nonfinite teacher score in guidance monitor")
                totals["signal"] += mask * signal
                totals["best"] += mask * (positive - old)
                totals["negative"] += mask * (bad - old)
                totals["abs"] += mask * abs(signal)
                totals["D"] += mask * abs(positive - old)
                count += mask
        if count <= 0:
            raise ValueError("guidance monitor requires active generated tokens")
        episodes[episode.attempt_id] = {
            "reward": episode.reward,
            "active_tokens": count,
            **{name: value / count for name, value in totals.items()},
        }
    if used != samples.keys():
        raise ValueError("teacher samples do not match the complete policy batch")
    groups = []
    for group_id, rows in batch.groups().items():
        values = [episodes[row.attempt_id] for row in rows]
        rewards = [row["reward"] for row in values]
        signals = [row["signal"] for row in values]
        variance = _covariance(rewards, rewards)
        groups.append(
            {
                "group_id": group_id,
                "task_id": rows[0].task_id,
                "reward_mean": _mean(rewards),
                "reward_variance": variance,
                "guidance_mean": _mean(signals),
                "guidance_abs": _mean([row["abs"] for row in values]),
                "D": _mean([row["D"] for row in values]),
                "guidance_variance": _covariance(signals, signals),
                "covariance": _covariance(rewards, signals),
                "best_margin_covariance": _covariance(
                    rewards, [row["best"] for row in values]
                ),
                "negative_margin_covariance": _covariance(
                    rewards, [row["negative"] for row in values]
                ),
                "informative": variance > 0,
                "attempt_ids": [row.attempt_id for row in rows],
            }
        )
    informative = [row for row in groups if row["informative"]]
    return {
        "D": _mean([row["D"] for row in groups]),
        "H": _mean([row["covariance"] for row in informative]) if informative else None,
        "all_group_covariance": _mean([row["covariance"] for row in groups]),
        "informative_fraction": len(informative) / len(groups),
        "informative_covariance": _mean([row["covariance"] for row in informative])
        if informative
        else None,
        "reward_mean": _mean([row["reward_mean"] for row in groups]),
        "reward_variance": _mean([row["reward_variance"] for row in groups]),
        "guidance_abs": _mean([row["guidance_abs"] for row in groups]),
        "best_margin_covariance": _mean(
            [row["best_margin_covariance"] for row in groups]
        ),
        "negative_margin_covariance": _mean(
            [row["negative_margin_covariance"] for row in groups]
        ),
        "group_count": len(groups),
        "groups": groups,
        "episodes": episodes,
    }
