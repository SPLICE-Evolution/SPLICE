"""Transfer complete repository rollouts through Slime's public rollout hooks."""

from __future__ import annotations

import json
import os
from pathlib import Path

from ..grpo import group_advantages
from ..records import PolicyTrainingBatch
from .config import training_batch_layout


def policy_samples(
    batch,
    sample_type,
    *,
    normalize_std=True,
    guidance=None,
    advantage_centering="condition",
):
    advantages = group_advantages(
        batch, normalize_std=normalize_std, centering=advantage_centering
    )
    groups = {key: index for index, key in enumerate(batch.groups())}
    result = []
    sample_index = 0
    for rollout_index, row in enumerate(batch.rollouts):
        turns = []
        for turn in row.turns:
            sample = sample_type(
                group_index=groups[row.group_id],
                index=sample_index,
                rollout_id=rollout_index,
                prompt=turn.rendered_prompt,
                tokens=list(turn.prompt_ids + turn.output_ids),
                response=turn.generated_text,
                response_length=len(turn.output_ids),
                reward=row.reward,
                loss_mask=list(turn.loss_mask),
                rollout_log_probs=list(turn.output_logprobs),
                metadata={
                    "attempt_id": row.attempt_id,
                    "policy_version": row.policy_version,
                    "skill_version": row.skill_version,
                    "splice_advantage": advantages[row.attempt_id],
                },
                status=(
                    sample_type.Status.TRUNCATED
                    if turn.finish_reason == "length"
                    else sample_type.Status.COMPLETED
                ),
            )
            turns.append(sample)
            sample_index += 1
        result.append(turns)
    return result


class FrozenDataSource:
    def __init__(self, args):
        self.request_path = Path(os.environ["SPLICE_TRAIN_REQUEST"])

    @property
    def request(self):
        # A persistent worker atomically replaces this small control record only
        # between updates. The corresponding frozen batch remains immutable.
        return json.loads(self.request_path.read_text())

    def save(self, rollout_id):
        pass  # The immutable request is the complete data cursor.

    def load(self, rollout_id):
        pass


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    from slime.rollout.base_types import RolloutFnTrainOutput
    from slime.utils.types import Sample

    request = data_source.request
    if evaluation or rollout_id != request["rollout_id"]:
        raise ValueError("Slime must execute exactly the protocol's frozen update")
    if request.get("persistent"):
        rollout_batch, global_batch, optimizer_steps = training_batch_layout(
            request, request["config"]
        )
        args.rollout_batch_size = rollout_batch
        args.global_batch_size = global_batch
        args.num_steps_per_rollout = optimizer_steps
    batch = PolicyTrainingBatch.from_mapping(request["batch"])
    samples = policy_samples(
        batch,
        Sample,
        normalize_std=request["normalize_std"],
        guidance=request.get("guidance"),
        advantage_centering=request["config"]["advantage_centering"],
    )
    return RolloutFnTrainOutput(samples=samples, metrics={})


def post_process_rewards(args, samples):
    # Never regroup flattened turns: turns share their episode's precomputed advantage.
    return (
        [float(row.reward) for row in samples],
        [float(row.metadata["splice_advantage"]) for row in samples],
    )
