"""Pack native per-expert exports into the pinned Qwen3.5 HF tensor layout."""

from __future__ import annotations

import json
import re
from contextlib import ExitStack


def expert_tensor_plan(source_index, exported_index, num_experts):
    """Require every expert, in numeric order, before changing any export file."""
    if type(num_experts) is not int or num_experts < 1:
        raise ValueError("num_experts must be a positive integer")
    plan = {}
    exported = exported_index["weight_map"]
    for target in sorted(source_index["weight_map"]):
        match = re.fullmatch(
            r"(model\.language_model\.layers\.\d+\.mlp\.experts)\.(gate_up_proj|down_proj)",
            target,
        )
        if match is None or target in exported:
            continue
        prefix, projection = match.groups()
        suffixes = (
            ("gate_proj", "up_proj") if projection == "gate_up_proj" else ("down_proj",)
        )
        groups = tuple(
            tuple(f"{prefix}.{expert}.{suffix}.weight" for suffix in suffixes)
            for expert in range(num_experts)
        )
        missing = [name for group in groups for name in group if name not in exported]
        if missing:
            raise RuntimeError(f"incomplete MoE export for {target}: {missing}")
        plan[target] = groups
    return plan


def pack_expert_checkpoint(source, exported, source_index, exported_index, plan):
    """Losslessly concatenate gate/up and stack experts; never copy base experts."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    original_map = dict(exported_index["weight_map"])
    new_map = dict(original_map)
    removed = set()
    for target, groups in plan.items():
        with safe_open(
            source / source_index["weight_map"][target], framework="pt", device="cpu"
        ) as reader:
            expected_shape = tuple(reader.get_slice(target).get_shape())
            expected_dtype = reader.get_slice(target).get_dtype()
        names = [name for group in groups for name in group]
        with ExitStack() as stack:
            readers = {
                shard: stack.enter_context(
                    safe_open(exported / shard, framework="pt", device="cpu")
                )
                for shard in sorted({original_map[name] for name in names})
            }
            first = readers[original_map[names[0]]].get_tensor(names[0])
            packed = torch.empty(expected_shape, dtype=first.dtype)
            if expected_shape[0] != len(groups):
                raise RuntimeError(f"wrong expert count in base metadata: {target}")
            for expert, group in enumerate(groups):
                pieces = []
                for name in group:
                    reader = readers[original_map[name]]
                    if reader.get_slice(name).get_dtype() != expected_dtype:
                        raise RuntimeError(
                            f"expert dtype changed during export: {name}"
                        )
                    pieces.append(reader.get_tensor(name))
                value = torch.cat(pieces, dim=0) if len(pieces) == 2 else pieces[0]
                if tuple(value.shape) != expected_shape[1:]:
                    raise RuntimeError(f"expert shape changed during export: {group}")
                packed[expert].copy_(value)
        layer = target.split(".")[3]
        projection = target.rsplit(".", 1)[-1]
        filename = f"moe-layer-{layer}-{projection}.safetensors"
        save_file({target: packed}, exported / filename, metadata={"format": "pt"})
        del packed
        new_map[target] = filename
        removed.update(names)

    for name in removed:
        del new_map[name]
    # Eliminate the unpacked aliases, including those sharing a shard with
    # attention/router weights. A reader must see exactly one form per expert.
    for shard in sorted({original_map[name] for name in removed}):
        keep = {name for name, filename in new_map.items() if filename == shard}
        path = exported / shard
        if not keep:
            path.unlink()
            continue
        with safe_open(path, framework="pt", device="cpu") as reader:
            tensors = {name: reader.get_tensor(name).clone() for name in sorted(keep)}
        temporary = path.with_suffix(".repack.tmp")
        save_file(tensors, temporary, metadata={"format": "pt"})
        temporary.replace(path)
    result = {**exported_index, "weight_map": new_map}
    index = exported / "model.safetensors.index.json"
    temporary = index.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(index)
    return result
