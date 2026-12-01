"""Batch diagnostics derived from the exact frozen training episodes."""

import math
from statistics import mean


def policy_batch_metrics(batch):
    groups = list(batch.groups().values())
    deviations = [
        math.sqrt(
            sum((row.reward - mean(r.reward for r in group)) ** 2 for row in group)
            / (len(group) - 1)
        )
        for group in groups
    ]
    turns = [turn for row in batch.rollouts for turn in row.turns]
    generated = sum(len(turn.output_ids) for turn in turns)
    repeated = sum(
        left.generated_text == right.generated_text
        for row in batch.rollouts
        for left, right in zip(row.turns, row.turns[1:])
    )
    return {
        "rollout/episodes": len(batch.rollouts),
        "rollout/groups": len(groups),
        "rollout/generated_tokens": generated,
        "rollout/prompt_tokens": sum(len(turn.prompt_ids) for turn in turns),
        "rollout/mean_turns": len(turns) / len(batch.rollouts),
        "rollout/mean_output_tokens": generated / len(batch.rollouts),
        "rollout/zero_reward_fraction": mean(row.reward == 0 for row in batch.rollouts),
        "rollout/group_reward_std": mean(deviations),
        "rollout/zero_variance_group_fraction": mean(
            value == 0 for value in deviations
        ),
        "rollout/length_limit_turn_fraction": mean(
            turn.finish_reason == "length" for turn in turns
        ),
        "rollout/repeated_text_turn_fraction": repeated
        / max(1, len(turns) - len(batch.rollouts)),
        # This is a sampled-token diagnostic, not the full distribution entropy.
        "rollout/sampled_token_nll": -sum(sum(turn.output_logprobs) for turn in turns)
        / generated,
    }
