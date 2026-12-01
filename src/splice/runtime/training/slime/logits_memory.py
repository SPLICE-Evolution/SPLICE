"""Opt-in native vocabulary loss with bounded FP32 temporary storage."""

from __future__ import annotations

import json


def validate_native_args(args):
    expected = {
        "bf16": True,
        "fp16": False,
        "context_parallel_size": 1,
        "pipeline_model_parallel_size": 1,
        "allgather_cp": False,
        "rollout_temperature": 1.0,
        "rollout_top_p": 1.0,
        "rollout_top_k": -1,
        "entropy_coef": 0.0,
        "overlap_grad_reduce": False,
        "recompute_loss_function": False,
    }
    if any(getattr(args, name, None) != value for name, value in expected.items()):
        raise ValueError(
            "memory-efficient logits require BF16, CP1/PP1 and full-vocabulary temperature-one scoring"
        )
    native_policy = getattr(args, "loss_type", None) == "policy_loss"
    native_csd = (
        getattr(args, "loss_type", None) == "custom_loss"
        and getattr(args, "custom_loss_function_path", None)
        == "splice.runtime.training.slime.contrastive.loss"
    )
    if not (native_policy or native_csd):
        raise ValueError(
            "memory-efficient logits require native policy loss or SPLICE CSD"
        )
    if args.log_probs_chunk_size <= 0:
        raise ValueError(
            "memory-efficient logits require a positive log-prob chunk size"
        )


def calculate_chunked_log_probs(
    logits, tokens, tp_group, *, chunk_size, with_entropy, with_entropy_grad
):
    """Use the pinned FP32 vocabulary kernel, recomputing one chunk at a time.

    The model output remains BF16. The native kernel converts its input to FP32
    before all vocabulary reductions, exactly as in the original implementation.
    Checkpointing each chunk avoids retaining every chunk's FP32 softmax for the
    entire backward pass. No model or sampling computation is checkpointed here.
    """
    import torch
    from slime.utils.ppo_utils import _calculate_log_probs_and_entropy_chunk
    from torch.utils.checkpoint import checkpoint

    if chunk_size <= 0 or logits.ndim != 2 or tokens.shape != logits.shape[:1]:
        raise ValueError("invalid chunked vocabulary inputs")
    if logits.dtype != torch.bfloat16:
        raise ValueError("memory-efficient vocabulary input must be BF16")
    logits = logits.contiguous()
    if logits.shape[0] == 0:
        empty = torch.empty((0,), dtype=torch.float32, device=logits.device)
        return empty, empty if with_entropy else None

    def compute(values, targets):
        return _calculate_log_probs_and_entropy_chunk(
            values,
            targets,
            tp_group,
            with_entropy=with_entropy,
            with_entropy_grad=with_entropy_grad,
            log_prob_keep_mask=None,
        )

    # Preserve Slime's exact chunk boundaries and collective call order.
    count = (logits.shape[0] - 1) // chunk_size + 1
    outputs, entropies = [], []
    for values, targets in zip(
        logits.chunk(count, dim=0), tokens.chunk(count, dim=0), strict=True
    ):
        if torch.is_grad_enabled() and values.requires_grad:
            output, entropy = checkpoint(
                compute,
                values,
                targets,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            output, entropy = compute(values, targets)
        outputs.append(output)
        if entropy is not None:
            entropies.append(entropy)
    return torch.cat(outputs, dim=0), (
        torch.cat(entropies, dim=0) if entropies else None
    )


def make_logprob_getter(backend):
    """Retain the native target construction and response extraction functions."""
    import torch

    observed_modes = set()

    def get_log_probs_and_entropy(
        logits,
        *,
        args,
        unconcat_tokens,
        total_lengths,
        response_lengths,
        with_entropy=False,
        non_loss_data=True,
        top_p_token_ids=None,
        top_p_token_offsets=None,
    ):
        validate_native_args(args)
        if (
            logits.dtype != torch.bfloat16
            or logits.ndim != 3
            or logits.shape[0] != 1
            or not non_loss_data
            or top_p_token_ids is not None
            or top_p_token_offsets is not None
        ):
            raise ValueError("unsupported memory-efficient log-prob request")
        mode = (
            "gradient"
            if torch.is_grad_enabled() and logits.requires_grad
            else "forward_only"
        )
        if mode not in observed_modes:
            print(
                json.dumps(
                    {
                        "event": "memory_efficient_logits_observed",
                        "mode": mode,
                        "input_dtype": str(logits.dtype),
                        "vocabulary_compute_dtype": "float32",
                    }
                ),
                flush=True,
            )
            observed_modes.add(mode)
        values = logits.squeeze(0).contiguous()
        targets = backend._build_shifted_tokens(
            values.shape[0],
            values.device,
            unconcat_tokens,
            total_lengths,
            response_lengths,
            False,
        )
        log_probs, entropy = calculate_chunked_log_probs(
            values,
            targets,
            backend.mpu.get_tensor_model_parallel_group(),
            chunk_size=args.log_probs_chunk_size,
            with_entropy=with_entropy,
            with_entropy_grad=with_entropy and args.entropy_coef != 0,
        )
        log_probs, entropies = backend._extract_per_sample(
            log_probs.squeeze(-1), entropy, total_lengths, response_lengths, False
        )
        result = {"log_probs": log_probs}
        if with_entropy:
            result["entropy"] = entropies
        return torch.empty((0,), device=values.device), result

    get_log_probs_and_entropy._splice_memory_efficient_logits = True
    return get_log_probs_and_entropy


def _model_precision_output(module, inputs, kwargs):
    if kwargs.get("fp32_output") is True or not module.bf16:
        raise ValueError("memory-efficient logits require BF16 model outputs")
    return inputs, {**kwargs, "fp32_output": False}


def install_memory_efficient_logits(models, args):
    """Install only in an explicitly configured, process-private training actor."""
    from megatron.core.transformer.module import Float16Module
    from slime.backends.megatron_utils import actor, loss

    validate_native_args(args)
    wrappers = [
        module
        for model in models
        for module in model.modules()
        if isinstance(module, Float16Module)
    ]
    if len(wrappers) != len(models) or not wrappers:
        raise ValueError("expected one native Float16Module per model chunk")
    for module in wrappers:
        if not getattr(module, "_splice_memory_efficient_logits", False):
            module.register_forward_pre_hook(_model_precision_output, with_kwargs=True)
            module._splice_memory_efficient_logits = True
    if not getattr(
        loss.get_log_probs_and_entropy, "_splice_memory_efficient_logits", False
    ):
        getter = make_logprob_getter(loss)
        loss.get_log_probs_and_entropy = getter
        actor.get_log_probs_and_entropy = getter
    print(
        json.dumps(
            {
                "event": "memory_efficient_logits_installed",
                "model_wrappers": len(wrappers),
                "model_output_dtype": "bfloat16",
                "vocabulary_compute_dtype": "float32",
                "chunk_size": args.log_probs_chunk_size,
                "recompute_vocabulary_chunks": True,
            }
        ),
        flush=True,
    )
