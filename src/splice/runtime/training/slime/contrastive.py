"""A separate sampled-token loss through pinned Slime's custom-loss interface."""

import json
import os
from functools import lru_cache
from importlib import import_module


def native_loss_with_log_probs(args, batch, logits, reduce):
    """Reuse native student probabilities for CSD, including their autograd graph.

    Each private Ray training actor runs one loss call at a time. Capture only
    this synchronous native loss call and restore the backend even on failure.
    This does not cache probabilities across microbatches or optimizer updates.
    """
    backend = import_module("slime.backends.megatron_utils.loss")
    original = backend.get_log_probs_and_entropy
    probabilities = None

    def capture(current_logits, **kwargs):
        nonlocal probabilities
        result = original(current_logits, **kwargs)
        if current_logits is logits:
            probabilities = result[1]["log_probs"]
        return result

    backend.get_log_probs_and_entropy = capture
    try:
        loss, metrics = backend.policy_loss_function(args, batch, logits, reduce)
    finally:
        backend.get_log_probs_and_entropy = original
    return loss, metrics, probabilities


def install_sample_identity():
    """Carry native sample IDs through microbatch packing on this dedicated worker."""
    from slime.backends.megatron_utils.data import DataIterator

    original = DataIterator.get_next

    def get_next(self, keys):
        return original(self, tuple(dict.fromkeys((*keys, "sample_indices"))))

    DataIterator.get_next = get_next


@lru_cache(maxsize=1)
def frozen_request():
    with open(os.environ["SPLICE_TRAIN_REQUEST"]) as stream:
        request = json.load(stream)
    if request["phase"] != "contrastive":
        raise ValueError("contrastive loss requires its frozen training request")
    return request


def loss(args, batch, logits, reduce):
    import torch

    from ..contrastive import clipped_surrogate

    request = frozen_request()
    trainer_scoring = request.get("config", {}).get("trainer_scoring", False)
    if request["guidance"].get("scoring_status") == "pending" and not trainer_scoring:
        raise RuntimeError("optimizer cannot consume unscored teacher placeholders")
    if args.context_parallel_size != 1:
        raise ValueError(
            "initial SPLICE contrastive backend requires context parallel size 1"
        )
    rl, metrics, native_log_probs = native_loss_with_log_probs(
        args, batch, logits, reduce
    )
    samples = request["guidance"]["samples"]
    mixed = request["guidance"]["mode"] == "mixed_grpo_bare_csd"
    if mixed and (
        args.calculate_per_token_loss
        or args.use_tis
        or args.get_mismatch_metrics
        or getattr(args, "custom_pg_loss_reducer_function_path", None) is not None
    ):
        raise ValueError("mixed CSD requires the per-episode loss reducer")
    signals, weights = [], []
    for index, length, tokens in zip(
        batch["sample_indices"],
        batch["response_lengths"],
        batch["unconcat_tokens"],
        strict=True,
    ):
        row = samples[index]
        if (
            row["sample_index"] != index
            or len(row["signal"]) != length
            or tokens[-length:].tolist() != row["output_ids"]
        ):
            raise ValueError("packed microbatch does not match frozen teacher signals")
        signals.extend(row["signal"])
        weights.extend(
            [row["csd_weight"] if mixed or "csd_mask" in request["guidance"] else 1.0]
            * length
        )
    signal = torch.tensor(signals, dtype=logits.dtype, device=logits.device)
    weight = torch.tensor(weights, dtype=logits.dtype, device=logits.device)
    config = request["guidance"]["config"]
    scale = request["guidance"]["csd_normalization"]["scale"] if mixed else 1.0
    auxiliary = rl.new_zeros(())
    old = torch.cat(
        batch["rollout_log_probs"] if args.use_rollout_logprobs else batch["log_probs"]
    )
    current = old.detach()
    # Both losses act on the same student output and sampling context. Keep
    # native old probabilities fixed and share the current differentiable
    # log-probabilities; a second full-vocabulary graph is unnecessary.
    if scale != 0 and any(value > 0 for value in weights):
        if native_log_probs is None:
            raise RuntimeError(
                "native policy loss did not expose current log-probabilities"
            )
        current = torch.cat(native_log_probs)
    mask_diagnostics = None
    if trainer_scoring:
        from .trainer_guidance import current_signals

        signal, weight, scale, mask_diagnostics = current_signals(batch, current, old)
    if scale != 0 and bool((weight > 0).any()):
        # Excluded trajectories must not produce inf * 0 in the auxiliary loss.
        # Their original probabilities still participate in GRPO and reference KL.
        csd_current = torch.where(weight > 0, current, 0.0)
        csd_old = torch.where(weight > 0, old, 0.0)
        auxiliary = scale * reduce(
            weight
            * clipped_surrogate(csd_current, csd_old, signal, clip=config["ratio_clip"])
        )
    total = rl + config["coefficient"] * auxiliary
    if mask_diagnostics is not None:
        raw, keep = mask_diagnostics
        removed = weight * (~keep)
        # Additive statistics under the ORIGINAL native reducer; fractions are
        # computed after aggregation, never averaged across microbatches/ranks.
        metrics.update(
            csd_raw_guidance_abs=(scale * reduce(weight * raw.abs())).detach(),
            csd_mask_removed_weight=reduce(removed).detach(),
            csd_mask_removed_guidance_abs=(
                scale * reduce(removed * raw.abs())
            ).detach(),
            csd_mask_removed_guidance_signed=(scale * reduce(removed * raw)).detach(),
            csd_mask_removed_guidance_positive=(
                scale * reduce(removed * raw.clamp(min=0))
            ).detach(),
            csd_mask_removed_guidance_negative=(
                scale * reduce(removed * (-raw).clamp(min=0))
            ).detach(),
        )
    metrics.update(
        rl_loss=rl.detach(),
        csd_loss=auxiliary.detach(),
        csd_weighted_loss=(config["coefficient"] * auxiliary).detach(),
        loss=total.detach(),
        guidance_abs=reduce(signal.abs()).detach(),
        guidance_positive=reduce((signal > 0).to(signal.dtype)).detach(),
        guidance_negative=reduce((signal < 0).to(signal.dtype)).detach(),
        csd_active_weight=reduce(weight).detach(),
        csd_effective_guidance_abs=(scale * reduce(weight * signal.abs())).detach(),
    )
    return total, metrics
