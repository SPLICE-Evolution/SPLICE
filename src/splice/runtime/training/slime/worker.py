"""GPU-only entry point. One frozen batch, one optimizer update, one checkpoint."""

from __future__ import annotations

import json
import os
from contextlib import nullcontext
from importlib.metadata import version


def reporting_actor(debug_anomaly=False):
    from slime.backends.megatron_utils.actor import MegatronTrainRayActor
    from slime.observability import logging_utils

    class ReportingActor(MegatronTrainRayActor):
        def init(self, *positional, **keywords):
            with open(os.environ["SPLICE_TRAIN_REQUEST"]) as stream:
                frozen = json.load(stream)
            if frozen["config"].get("memory_efficient_logits", False):
                from .config import validate_memory_efficient_request

                validate_memory_efficient_request(
                    frozen,
                    config=frozen["config"],
                    trainer_scoring=frozen["config"].get("trainer_scoring", False),
                )
            if frozen["phase"] == "contrastive":
                from .contrastive import install_sample_identity

                install_sample_identity()
            if version("transformer-engine") == "2.10.0":
                import torch
                from transformer_engine.pytorch.optimizers import FusedAdam

                from splice.runtime.training.slime.optimizer_restore import (
                    install_fp32_state_restore,
                )

                install_fp32_state_restore(torch, FusedAdam)
            result = super().init(*positional, **keywords)
            from .model_config import uses_qwen35_moe

            if (
                uses_qwen35_moe(frozen["config"])
                and frozen["config"].get("tensor_parallel_size", 1) > 1
            ):
                from slime_plugins.models.qwen3_5 import Attention

                from .tp_replicas import mark_replicated_attention_parameters

                mark_replicated_attention_parameters(self.model, Attention)
            if frozen["config"].get("memory_efficient_logits", False):
                from .logits_memory import install_memory_efficient_logits

                install_memory_efficient_logits(self.model, self.args)
            if frozen["config"].get("empty_cuda_cache_at_boundaries", False):
                from .cuda_cache import install_cache_release

                if not frozen["config"].get("memory_efficient_logits", False):
                    raise ValueError("cache release requires memory-efficient logits")
                self._splice_cache_release = install_cache_release(
                    self.model,
                    self.optimizer,
                    self.args,
                    garbage_collection_threshold=frozen["config"].get(
                        "allocator_garbage_collection_threshold"
                    ),
                )
            return result

        def train(self, *positional, **keywords):
            import torch

            recorded = []
            original = logging_utils.log

            def capture(config, metrics, step_key):
                if step_key == "train/step":
                    recorded.append(
                        {key: float(value) for key, value in metrics.items()}
                    )
                return original(config, metrics, step_key=step_key)

            logging_utils.log = capture
            try:
                cache_release = getattr(self, "_splice_cache_release", None)
                if cache_release is not None:
                    rollout_id = positional[0] if positional else keywords["rollout_id"]
                    cache_release.begin_rollout(rollout_id)
                diagnostic = (
                    torch.autograd.detect_anomaly(check_nan=True)
                    if debug_anomaly
                    else nullcontext()
                )
                with diagnostic:
                    super().train(*positional, **keywords)
                with open(os.environ["SPLICE_TRAIN_REQUEST"]) as stream:
                    request = json.load(stream)
                if request["phase"] == "contrastive" and request["config"].get(
                    "trainer_scoring"
                ):
                    from .trainer_guidance import save_scored_rows

                    save_scored_rows()
            finally:
                logging_utils.log = original
            return recorded

    return ReportingActor
