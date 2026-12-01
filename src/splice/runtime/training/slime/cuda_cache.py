"""Release unused CUDA allocator segments at opt-in native GRPO boundaries."""

from __future__ import annotations

import functools
import json
import os
import time

from .logits_memory import validate_native_args


class CacheRelease:
    def __init__(self, torch, wrappers, garbage_collection_threshold=None):
        self.torch = torch
        self.wrappers = tuple(wrappers)
        self.rollout_id = None
        self.optimizer_steps = 0
        self.forward_calls = 0
        self.garbage_collection_threshold = garbage_collection_threshold

    def begin_rollout(self, rollout_id):
        self.rollout_id = rollout_id
        self.optimizer_steps = 0
        self.forward_calls = 0

    def memory(self):
        cuda = self.torch.cuda
        stats = cuda.memory_stats()
        free, total = cuda.mem_get_info()
        return {
            "allocated": cuda.memory_allocated(),
            "reserved": cuda.memory_reserved(),
            "max_allocated": cuda.max_memory_allocated(),
            "max_reserved": cuda.max_memory_reserved(),
            "device_free": free,
            "device_total": total,
            "allocation_retries": stats.get("num_alloc_retries", 0),
            "ooms": stats.get("num_ooms", 0),
            "device_allocations": stats.get("num_device_alloc", 0),
            "device_frees": stats.get("num_device_free", 0),
            "max_split_size": stats.get("max_split_size"),
            "inactive_split": stats.get("inactive_split_bytes.all.current", 0),
            "requested_peak": stats.get("requested_bytes.all.peak", 0),
        }

    def emit(self, event, **values):
        print(
            json.dumps(
                {
                    "event": event,
                    "time": time.time(),
                    "pid": os.getpid(),
                    "rank": self.torch.distributed.get_rank(),
                    "rollout_id": self.rollout_id,
                    "native_step_in_call": self.optimizer_steps,
                    "forward_calls": self.forward_calls,
                    **values,
                }
            ),
            flush=True,
        )

    def release(self, boundary, **values):
        before = self.memory()
        self.torch.cuda.empty_cache()
        after = self.memory()
        self.emit(
            "cuda_cache_released",
            boundary=boundary,
            before=before,
            after=after,
            **values,
        )
        self.torch.cuda.reset_peak_memory_stats()

    def before_forward(self, module, inputs, kwargs):
        tokens = kwargs.get("input_ids")
        if tokens is None:
            tokens = kwargs.get("tokens")
        if tokens is None and inputs:
            tokens = inputs[0]
        token_count = tokens.numel() if tokens is not None else None
        self.forward_calls += 1
        self.release(
            "microbatch_forward",
            phase="training" if self.torch.is_grad_enabled() else "forward_only",
            packed_tokens=token_count,
        )
        # A None return preserves the original positional and keyword inputs.

    def wrap_step(self, step):
        @functools.wraps(step)
        def wrapped(*args, **kwargs):
            self.release("optimizer_step", phase="training")
            result = step(*args, **kwargs)
            self.emit("cuda_cache_optimizer_completed", memory=self.memory())
            self.optimizer_steps += 1
            return result

        return wrapped


def enable_allocator_gc(torch, threshold):
    """Enable native GC without lowering the original per-process memory limit.

    In pinned PyTorch 2.9, the environment threshold alone is inert: native GC
    also requires setMemoryFraction to have been called. Explicitly setting its
    existing default of 1.0 enables that path. No tensor or RNG state changes.
    """
    if type(threshold) not in {int, float} or not 0 < threshold < 1:
        raise ValueError("allocator GC threshold must be between 0 and 1")
    if torch.cuda.get_allocator_backend() != "native":
        raise ValueError("allocator GC requires the native CUDA allocator")
    settings = torch.cuda.memory._snapshot()["allocator_settings"]
    if settings["garbage_collection_threshold"] != threshold:
        raise ValueError("parsed allocator GC threshold differs from the frozen config")
    if torch.cuda.get_per_process_memory_fraction() != 1.0:
        raise ValueError("allocator GC must not replace an existing memory limit")
    torch.cuda.set_per_process_memory_fraction(1.0)
    fraction = torch.cuda.get_per_process_memory_fraction()
    if fraction != 1.0:
        raise ValueError("native allocator memory fraction was not installed")
    return {
        "threshold": threshold,
        "memory_fraction": fraction,
        "explicitly_enabled": True,
    }


def install_cache_release(
    models, optimizer, args, *, garbage_collection_threshold=None
):
    """Keep tensor values, optimizer state and the native update order unchanged.

    PP1 executes each microbatch's backward before the next forward. The hook
    belongs to the outer Float16Module, so transformer-layer recomputation does
    not invoke it. The optimizer wrapper runs once on the outer optimizer,
    including when that optimizer internally owns several chained optimizers.
    """
    import torch
    from megatron.core.transformer.module import Float16Module

    validate_native_args(args)
    if (
        len(models) != 1
        or getattr(args, "overlap_moe_expert_parallel_comm", False)
        or getattr(args, "hybrid_context_parallel", False)
    ):
        raise ValueError("cache release requires the non-overlapped PP1 schedule")
    wrappers = tuple(
        module
        for model in models
        for module in model.modules()
        if isinstance(module, Float16Module)
    )
    if not wrappers or len(wrappers) != len(models):
        raise ValueError("expected one native Float16Module per model chunk")
    if optimizer is None or not callable(getattr(optimizer, "step", None)):
        raise ValueError("cache release requires the native optimizer")
    previous = getattr(optimizer, "_splice_cache_release", None)
    if previous is not None:
        if previous.wrappers != wrappers:
            raise ValueError("cache release was installed for different model wrappers")
        if previous.garbage_collection_threshold != garbage_collection_threshold:
            raise ValueError(
                "cache release was installed with a different GC threshold"
            )
        return previous
    if any(getattr(module, "_splice_cache_release", None) for module in wrappers):
        raise ValueError("model wrapper already belongs to another optimizer")
    gc_settings = (
        enable_allocator_gc(torch, garbage_collection_threshold)
        if garbage_collection_threshold is not None
        else None
    )
    guard = CacheRelease(torch, wrappers, garbage_collection_threshold)
    for module in wrappers:
        module.register_forward_pre_hook(guard.before_forward, with_kwargs=True)
        module._splice_cache_release = guard
    optimizer.step = guard.wrap_step(optimizer.step)
    optimizer._splice_cache_release = guard
    guard.emit(
        "cuda_cache_release_installed",
        model_wrappers=len(wrappers),
        memory=guard.memory(),
        allocator_config=os.environ.get(
            "PYTORCH_ALLOC_CONF", os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
        ),
        garbage_collection=gc_settings,
    )
    return guard
