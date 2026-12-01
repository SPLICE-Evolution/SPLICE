"""Translate local model architecture into Slime arguments, independently of API names."""

from __future__ import annotations

import json
from pathlib import Path

QWEN35_SPEC = ("slime_plugins.models.qwen3_5", "get_qwen3_5_spec")


def read_model_config(model_path):
    config = json.loads((Path(model_path) / "config.json").read_text())
    return config, config.get("text_config", config)


def argument_value(arguments, name, default=None):
    """Read an option in either --name value or --name=value form."""
    result = default
    for index, argument in enumerate(arguments):
        if argument == name and index + 1 < len(arguments):
            result = arguments[index + 1]
        elif argument.startswith(name + "="):
            result = argument.split("=", 1)[1]
    return result


def uses_qwen35_moe(config):
    """Whether the Qwen-specific training hooks apply to the actual model/spec."""
    path = config["model_path"] if isinstance(config, dict) else config.model_path
    explicit = (
        config.get("model_args", ()) if isinstance(config, dict) else config.model_args
    )
    full, text = read_model_config(path)
    if text.get("model_type", full.get("model_type")) not in {
        "qwen3_5_moe",
        "qwen3_5_moe_text",
    }:
        return False
    if not explicit:
        return True
    if argument_value(explicit, "--custom-model-provider-path"):
        return False
    for index in reversed(range(len(explicit))):
        value = explicit[index]
        if value == "--spec":
            return tuple(explicit[index + 1 : index + 3]) == QWEN35_SPEC
        if value.startswith("--spec="):
            return (
                value.split("=", 1)[1],
                *explicit[index + 1 : index + 2],
            ) == QWEN35_SPEC
    return False


def model_arguments(config):
    """Explicit arguments replace auto-configuration; they never inherit a Qwen profile."""
    if config.model_args:
        return list(config.model_args)
    full, text = read_model_config(config.model_path)
    family = text.get("model_type", full.get("model_type"))
    if full.get("model_type") not in {"qwen3_5", "qwen3_5_moe"} or family not in {
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
    }:
        raise ValueError(
            f"No automatic Slime architecture configuration for {family!r}; "
            "set training.model_args to the model's complete Slime model arguments"
        )
    moe = family in {"qwen3_5_moe", "qwen3_5_moe_text"}
    rope = text.get("rope_parameters", text.get("rope_scaling")) or {}
    args = ["--spec", *QWEN35_SPEC, "--qk-layernorm", "--group-query-attention"]
    if not text.get("attention_bias", False):
        args.append("--disable-bias-linear")
    settings = {
        "num-attention-heads": text["num_attention_heads"],
        "num-query-groups": text["num_key_value_heads"],
        "kv-channels": text["head_dim"],
        "num-layers": text["num_hidden_layers"],
        "hidden-size": text["hidden_size"],
        "ffn-hidden-size": text[
            "moe_intermediate_size" if moe else "intermediate_size"
        ],
        "normalization": "RMSNorm",
        "position-embedding-type": "rope",
        "norm-epsilon": text["rms_norm_eps"],
        "rotary-percent": rope.get(
            "partial_rotary_factor", text.get("partial_rotary_factor", 0.25)
        ),
        "vocab-size": text["vocab_size"],
        "rotary-base": rope.get("rope_theta", text.get("rope_theta", 10000000)),
    }
    for name, value in settings.items():
        args.extend(["--" + name, str(value)])
    args.extend(["--use-gated-attention", "--apply-layernorm-1p", "--swiglu"])
    if text.get("attn_output_gate", True):
        args.append("--attention-output-gate")
    if not text.get("tie_word_embeddings", full.get("tie_word_embeddings", False)):
        args.append("--untie-embeddings-and-output-weights")
    if moe:
        settings = {
            "num-experts": text["num_experts"],
            "moe-layer-freq": (
                str(
                    [
                        int(i not in text["mlp_only_layers"])
                        for i in range(text["num_hidden_layers"])
                    ]
                )
                if text.get("mlp_only_layers")
                else "[1]*" + str(text["num_hidden_layers"])
            ),
            "moe-ffn-hidden-size": text["moe_intermediate_size"],
            "moe-shared-expert-intermediate-size": text[
                "shared_expert_intermediate_size"
            ],
            "moe-router-score-function": "softmax",
            "moe-router-topk": text["num_experts_per_tok"],
            "moe-router-dtype": "fp32",
            "moe-token-dispatcher-type": "alltoall",
            "moe-token-drop-policy": "probs",
            # The SPLICE objective has no auxiliary expert-balancing loss.
            "moe-aux-loss-coeff": 0,
        }
        for name, value in settings.items():
            args.extend(["--" + name, str(value)])
        args.extend(
            ["--moe-grouped-gemm", "--moe-permute-fusion", "--moe-shared-expert-gate"]
        )
    return args
