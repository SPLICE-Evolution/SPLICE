"""Group-relative targets, computed once per complete episode."""

import math

from .records import PolicyTrainingBatch


def group_advantages(
    batch: PolicyTrainingBatch,
    *,
    normalize_std: bool = True,
    std_correction: int = 1,
    epsilon: float = 1e-6,
    centering: str = "condition",
) -> dict[str, float]:
    """Choose the baseline while always retaining the complete group's scale."""
    if std_correction not in (0, 1) or epsilon <= 0:
        raise ValueError("GRPO requires std correction 0 or 1 and a positive epsilon")
    if centering not in {"joint", "condition"}:
        raise ValueError("GRPO centering must be joint or condition")
    advantages = {}
    for group in batch.groups().values():
        mean = sum(row.reward for row in group) / len(group)
        centered = [row.reward - mean for row in group]
        scale = 1.0
        if normalize_std:
            variance = sum(value * value for value in centered) / (
                len(group) - std_correction
            )
            scale = math.sqrt(variance) + epsilon
        centers = {}
        if centering == "condition":
            # Knowledge presence defines the experimental condition. Never
            # split by turn, success, reward, or the evolving document version.
            for present in {row.skill_version is not None for row in group}:
                rewards = [
                    row.reward
                    for row in group
                    if (row.skill_version is not None) == present
                ]
                centers[present] = math.fsum(rewards) / len(rewards)
        for row in group:
            center = centers[row.skill_version is not None] if centers else mean
            advantages[row.attempt_id] = (row.reward - center) / scale
    return advantages
