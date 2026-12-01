"""Task-balanced reward probes and frozen, raw-soft-reward CSD masks."""


def reward_switching_decision(
    *, batch_number, best_present, probe, threshold, minimum, maximum
):
    """Decide after the current student batch; D is deliberately not an input."""
    reason = "continue_training"
    if batch_number >= maximum:
        reason = "maximum_training_batches"
    elif not best_present and batch_number >= minimum:
        reason = "empty_knowledge"
    elif (
        batch_number >= minimum
        and probe is not None
        and probe["delta_soft"] <= threshold
    ):
        reason = (
            "no_usable_reward_signal"
            if probe["no_usable_reward_signal"]
            else "reward_gap_at_or_below_threshold"
        )
    return {
        "metric": "reward_gap",
        "switch": reason != "continue_training",
        "reason": reason,
        "phase_training_batch": batch_number,
        "threshold": threshold,
        "delta_soft": None if probe is None else probe["delta_soft"],
    }
