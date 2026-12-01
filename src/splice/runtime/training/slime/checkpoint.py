"""Complete text-policy exports, retaining frozen Qwen vision/MTP tensors when present."""

from __future__ import annotations

import json
import re
from pathlib import Path


def checkpoint_index(path):
    """Read indexed shards or the standard single-file safetensors checkpoint."""
    from safetensors import safe_open

    root = Path(path)
    index = root / "model.safetensors.index.json"
    if index.is_file():
        return json.loads(index.read_text())
    single = root / "model.safetensors"
    with safe_open(single, framework="pt", device="cpu") as reader:
        names = list(reader.keys())
    with single.open("rb") as stream:
        header_bytes = int.from_bytes(stream.read(8), "little")
    return {
        "metadata": {"total_size": single.stat().st_size - 8 - header_bytes},
        "weight_map": {name: single.name for name in names},
    }


def frozen_tensor_plan(
    source_index, exported_index, *, frozen_prefixes=("model.visual.", "mtp.")
):
    source, exported = source_index["weight_map"], exported_index["weight_map"]
    missing = set(source) - set(exported)
    invalid = {name for name in missing if not name.startswith(frozen_prefixes)}
    unexpected = set(exported) - set(source)
    if invalid or unexpected:
        raise RuntimeError(
            f"HF policy tensor mismatch: missing trainable={sorted(invalid)}, "
            f"unexpected={sorted(unexpected)}"
        )
    return {name: source[name] for name in sorted(missing)}


def complete_hf_checkpoint(source_path, exported_path):
    from safetensors import safe_open

    source, exported = Path(source_path), Path(exported_path)
    source_index = checkpoint_index(source)
    index_path = exported / "model.safetensors.index.json"
    exported_index = checkpoint_index(exported)
    config = json.loads((source / "config.json").read_text())
    text = config.get("text_config", config)
    qwen35 = text.get("model_type", config.get("model_type")) in {
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
    }
    packed_experts = 0
    if text.get("model_type") == "qwen3_5_moe_text":
        from .moe_checkpoint import expert_tensor_plan, pack_expert_checkpoint

        plan = expert_tensor_plan(source_index, exported_index, text["num_experts"])
        if plan:
            projected = dict(exported_index["weight_map"])
            for target, groups in plan.items():
                for group in groups:
                    for name in group:
                        del projected[name]
                projected[target] = "packed"
            frozen_tensor_plan(source_index, {"weight_map": projected})
            exported_index = pack_expert_checkpoint(
                source, exported, source_index, exported_index, plan
            )
            packed_experts = len(plan)
    missing = frozen_tensor_plan(
        source_index,
        exported_index,
        frozen_prefixes=("model.visual.", "mtp.") if qwen35 else (),
    )
    tensors = {}
    for shard in sorted(set(missing.values())):
        with safe_open(source / shard, framework="pt", device="cpu") as reader:
            for name, filename in missing.items():
                if filename == shard:
                    tensors[name] = reader.get_tensor(name)
    size = sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
    if tensors:
        from safetensors.torch import save_file

        filename = "frozen-parameters.safetensors"
        save_file(tensors, exported / filename, metadata={"format": "pt"})
        exported_index["weight_map"].update({name: filename for name in tensors})
        exported_index.setdefault("metadata", {}).setdefault("total_size", 0)
        exported_index["metadata"]["total_size"] += size
    single = exported / "model.safetensors"
    renamed = False
    if single.is_file() and len(set(exported_index["weight_map"].values())) > 1:
        # Transformers prefers this standard single-file name over the index.
        # Once an export has extra shards, keep only the indexed entry point.
        shard = exported / "model-main.safetensors"
        suffix = 1
        while shard.exists():
            shard = exported / f"model-main-{suffix}.safetensors"
            suffix += 1
        single.replace(shard)
        exported_index["weight_map"] = {
            name: shard.name if filename == single.name else filename
            for name, filename in exported_index["weight_map"].items()
        }
        renamed = True
    if tensors or renamed or not index_path.exists():
        temporary = index_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(exported_index, indent=2, sort_keys=True) + "\n"
        )
        temporary.replace(index_path)
    metadata_count = validate_checkpoint_metadata(
        source, exported, allow_qwen_cast=qwen35
    )
    return {
        "source_checkpoint": str(source),
        "frozen_tensor_count": len(tensors),
        "frozen_components": {
            "vision": sum(name.startswith("model.visual.") for name in tensors),
            "mtp": sum(name.startswith("mtp.") for name in tensors),
        },
        "frozen_bytes": size,
        "exported_tensor_count": len(exported_index["weight_map"]),
        "packed_expert_tensors": packed_experts,
        "shape_dtype_verified_tensors": metadata_count,
    }


def checkpoint_metadata(path):
    from safetensors import safe_open

    root = Path(path)
    index = checkpoint_index(root)
    result = {}
    for filename in sorted(set(index["weight_map"].values())):
        with safe_open(root / filename, framework="pt", device="cpu") as reader:
            for name in reader.keys():
                if index["weight_map"].get(name) != filename:
                    raise RuntimeError(f"unindexed or duplicate export tensor: {name}")
                value = reader.get_slice(name)
                result[name] = (value.get_shape(), value.get_dtype())
    if set(result) != set(index["weight_map"]):
        raise RuntimeError("indexed tensors are missing from checkpoint shards")
    return result


def validate_checkpoint_metadata(source, exported, *, allow_qwen_cast=False):
    expected, actual = checkpoint_metadata(source), checkpoint_metadata(exported)
    different = []
    for name in expected.keys() | actual.keys():
        before, after = expected.get(name), actual.get(name)
        if before == after:
            continue
        # The pinned base stores these small GDN parameters in FP32. Both the
        # pinned SGLang constructor and Megatron Float16Module load them in BF16.
        # Preserve that existing execution precision and document the cast;
        # every other dtype and every shape must match the immutable input.
        cast = (
            before
            and after
            and before[0] == after[0]
            and before[1] == "F32"
            and after[1] == "BF16"
        )
        cast = (
            allow_qwen_cast
            and cast
            and re.fullmatch(
                r"model\.language_model\.layers\.\d+\.linear_attn\.(A_log|norm\.weight)",
                name,
            )
        )
        if not cast:
            different.append(name)
    if different:
        raise RuntimeError(f"HF tensor shape/dtype mismatch: {different}")
    return len(actual)
