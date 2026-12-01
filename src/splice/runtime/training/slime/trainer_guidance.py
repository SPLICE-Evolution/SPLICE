"""Current self-teachers at native optimizer boundaries; Slime owns frozen old.

Only selected-token probabilities survive the no-grad teacher forwards. Bare
current probabilities come from the ordinary gradient-enabled student forward.
"""

import os
from pathlib import Path

from .config import training_batch_layout
from .contrastive import frozen_request

_batch = None
_scores = {}
_rows = {}
_step = 0
_scale = 0.0
_writer_rank = None


def prepare_batch(args, rollout_id, rollout_data):
    global _batch, _rows, _writer_rank
    _batch, _rows, _writer_rank = rollout_data, {}, None


def step_samples(request, step_id):
    """The native schedule groups consecutive complete episodes before DP packing."""
    from ..mixed_rollout import normalization
    from ..records import PolicyTrainingBatch

    _, size, _ = training_batch_layout(request, request["config"])
    batch = PolicyTrainingBatch.from_mapping(request["batch"])
    batch = PolicyTrainingBatch(
        batch.batch_id,
        batch.policy_version,
        batch.group_size,
        batch.rollouts[step_id * size : (step_id + 1) * size],
    )
    attempts = {r.attempt_id for r in batch.rollouts}
    guidance = request["guidance"]
    samples = [r for r in guidance["samples"] if r["attempt_id"] in attempts]
    scale = (
        normalization(batch, guidance["reward_gate"])["scale"]
        if (guidance["mode"] == "mixed_grpo_bare_csd")
        else 1.0
    )
    return samples, scale


def before_step(args, rollout_id, step_id, model, optimizer, scheduler):
    import torch
    import torch.distributed as dist
    from megatron.core import mpu
    from slime.backends.megatron_utils.data import get_data_iterator
    from slime.backends.megatron_utils.loss import get_log_probs_and_entropy
    from slime.backends.megatron_utils.model import forward_only

    global _scores, _step, _scale, _writer_rank
    _scores, _step = {}, step_id
    # Colocated Slime destroys communicators before train() returns. Capture
    # writer identity while this native step's groups are still resident.
    _writer_rank = (mpu.get_tensor_model_parallel_rank(), mpu.get_data_parallel_rank())
    request = frozen_request()
    samples, _scale = step_samples(request, step_id)

    # Native DP packing can put different turns of an episode on different ranks.
    # Every rank uses the same COMPLETE minibatch normalizer, but scores only its
    # own turns. Equal forward counts keep distributed parameter gathers aligned.
    start = sum(_batch["num_microbatches"][:step_id])
    stop = start + _batch["num_microbatches"][step_id]
    local = {
        _batch["sample_indices"][i]
        for mb in _batch["micro_batch_indices"][start:stop]
        for i in mb
    }
    jobs = [
        (r["sample_index"], label, payload)
        for r in samples
        if r.get("csd_weight", 1.0) > 0
        for label, payload in r.get("scoring_requests", {}).items()
        if label in {"best", "worst"}
    ]
    if not jobs:
        return
    own = [job for job in jobs if job[0] in local]
    count = torch.tensor(len(own), device="cuda", dtype=torch.long)
    dist.all_reduce(count, op=dist.ReduceOp.MAX, group=mpu.get_data_parallel_group())
    # Padding participates only in no-grad collectives, never in either loss.
    padded = own + [jobs[0]] * (int(count) - len(own))
    data = {
        "tokens": [],
        "total_lengths": [],
        "response_lengths": [],
        "loss_masks": [],
        "sample_indices": [],
    }
    for index, _, payload in padded:
        ids = payload["input_ids"]
        length = len(ids) - payload["logprob_start_len"] - 1
        data["tokens"].append(torch.tensor(ids, device="cuda", dtype=torch.long))
        data["total_lengths"].append(len(ids))
        data["response_lengths"].append(length)
        data["loss_masks"].append(torch.ones(length, device="cuda"))
        data["sample_indices"].append(index)
    data["micro_batch_indices"] = [[i] for i in range(len(padded))]
    result = forward_only(
        get_log_probs_and_entropy, args, model, get_data_iterator(data), [len(padded)]
    )
    for (index, label, _), values in zip(own, result["log_probs"], strict=False):
        _scores.setdefault(index, {})[label] = values.detach()


def current_signals(batch, current, old):
    """Called on sampled outputs in the current student forward, before backward."""
    import torch

    guidance = frozen_request()["guidance"]
    from ..contrastive import validate_token_gate

    token_gate = guidance.get("config", {}).get("token_gate", "adaptive")
    validate_token_gate(token_gate)
    samples = guidance["samples"]
    threshold = guidance.get("config", {}).get("joint_logprob_threshold")
    signals, weights, raw_signals, masks = [], [], [], []
    offset = 0
    for index, length in zip(
        batch["sample_indices"], batch["response_lengths"], strict=True
    ):
        row = samples[index]
        bare = current[offset : offset + length].detach()
        denominator = old[offset : offset + length].detach()
        scored = _scores.get(index)
        if threshold is not None and row.get("csd_weight", 0.0) > 0:
            required = {"best"} | (
                {"worst"} if "worst" in row.get("scoring_requests", {}) else set()
            )
            if not scored or not required <= scored.keys():
                raise ValueError("CSD mask requires complete current teacher scores")
            if any(
                value.shape != bare.shape or not bool(torch.isfinite(value).all())
                for value in (*scored.values(), denominator)
            ):
                raise ValueError("CSD mask requires aligned finite native scores")
        if scored:
            positive = scored["best"].to(bare)
            negative = scored.get("worst")
            u = positive - bare
            v = torch.zeros_like(u) if negative is None else negative.to(bare) - bare
            gamma = (-u * v).clamp(0, 1)
            if token_gate != "adaptive":
                gamma = (
                    torch.zeros_like(u) if token_gate == "zero" else torch.ones_like(u)
                )
            signal = torch.tanh(u - gamma * v)
            record = {
                "best_logprobs": positive.tolist(),
                "worst_logprobs": None if negative is None else negative.tolist(),
                "empty_student_logprobs": bare.tolist(),
                "positive_gap": u.tolist(),
                "negative_gap": v.tolist(),
                "gate": gamma.tolist(),
                "signal": signal.tolist(),
                "scoring_status": "complete",
            }
            if threshold is not None:
                from ..contrastive import low_probability_mask

                keep = low_probability_mask(bare, positive, threshold=threshold)
                if not bool(torch.isfinite(signal).all()):
                    raise ValueError("CSD mask cannot hide a nonfinite signal")
                record.update(
                    raw_signal=signal.tolist(),
                    token_probability_mask=keep.tolist(),
                    joint_logprob_threshold=threshold,
                )
                raw_signals.append(signal)
                masks.append(keep)
                signal = signal * keep
                record["signal"] = signal.tolist()
        else:
            signal = torch.zeros_like(bare)
            record = {}
            if threshold is not None:
                raw_signals.append(signal)
                masks.append(torch.ones_like(bare, dtype=torch.bool))
        signals.append(signal)
        weights.extend([row.get("csd_weight", 1.0) if scored else 0.0] * length)
        _rows[index] = {
            **row,
            **record,
            "old_logprobs": denominator.tolist(),
            "old_source": "trainer_batch_start",
            "optimizer_minibatch": _step + 1,
            "teacher_optimizer_step": frozen_request()["parent"]["optimizer_step"]
            + _step,
            "csd_normalization_scale": _scale,
        }
        offset += length
    diagnostics = (
        None
        if threshold is None
        else (torch.cat(raw_signals).detach(), torch.cat(masks).detach())
    )
    return torch.cat(signals).detach(), current.new_tensor(weights), _scale, diagnostics


def save_scored_rows():
    from ....artifacts import ArtifactStore

    if _writer_rank[0] == 0:
        request = frozen_request()
        root = Path(os.environ["SPLICE_TRAIN_REQUEST"]).parent
        ArtifactStore(root).write_json(
            f"guidance/{request['update_id']}/rank_{_writer_rank[1]}.json",
            list(_rows.values()),
        )
