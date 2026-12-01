"""Resolve the shared SGLang topology used by rollout and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _positive_integer(value: Any, location: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{location} must be a positive integer")
    return value


@dataclass(frozen=True, slots=True)
class SGLangServingProfile:
    gpu_type: str
    model_name: str
    tensor_parallel_size: int
    gpus_per_node: int
    replicas: int
    reserved_gpus: int
    reserved_for: str | None
    mem_fraction_static: float
    max_running_requests: int
    max_concurrency: int


def resolve_sglang_profile(
    config: dict[str, Any],
    *,
    model_name: str,
    method_name: str,
    colocate: bool = False,
) -> SGLangServingProfile:
    """Select one deterministic hardware/model/method serving profile."""

    gpu_type = str(config.get("gpu_type", "generic")).strip().casefold()
    gpu_profile = config.get("gpu_profiles", {}).get(gpu_type, {})
    request_setting = gpu_profile.get(
        "max_running_requests", config.get("max_running_requests", 16)
    )
    if isinstance(request_setting, dict):
        request_setting = request_setting.get(
            model_name, request_setting.get("default")
        )
        if request_setting is None:
            raise ValueError(
                "set max_running_requests for this model or supply a default"
            )

    gpus_per_node = _positive_integer(config["gpus_per_node"], "gpus_per_node")
    tensor_parallel_size = _positive_integer(
        config["tensor_parallel_size"], "tensor_parallel_size"
    )
    replicas = _positive_integer(config["default_replicas"], "default_replicas")
    reserved_gpus = 0
    reserved_for = None
    override = config.get("method_overrides", {}).get(method_name)
    if override is not None:
        gpus_per_node = _positive_integer(
            override.get("gpus_per_node", gpus_per_node),
            f"method_overrides.{method_name}.gpus_per_node",
        )
        replicas = _positive_integer(
            override.get("replicas", replicas),
            f"method_overrides.{method_name}.replicas",
        )
        reserved_gpus = override.get("reserved_gpus", 0)
        if type(reserved_gpus) is not int or reserved_gpus < 0:
            raise ValueError(
                f"method_overrides.{method_name}.reserved_gpus "
                "must be a nonnegative integer"
            )
        reserved_for = override.get("reserved_for")
        if reserved_for is not None and (
            not isinstance(reserved_for, str) or not reserved_for.strip()
        ):
            raise ValueError(
                f"method_overrides.{method_name}.reserved_for must be a nonempty string"
            )
    occupied = replicas * tensor_parallel_size + reserved_gpus
    if occupied != gpus_per_node:
        raise ValueError(
            "SGLang replicas × tensor parallel size + reserved GPUs must "
            f"exactly cover the node, got {occupied} of {gpus_per_node}"
        )

    mem_fraction_static = float(config["mem_fraction_static"])
    if not 0.0 < mem_fraction_static <= 1.0:
        raise ValueError("mem_fraction_static must be in (0, 1]")
    if colocate:
        reserved_fraction = float(
            gpu_profile.get(
                "colocate_mem_fraction_static",
                config.get("colocate_mem_fraction_static", mem_fraction_static),
            )
        )
        if not 0.0 < reserved_fraction <= mem_fraction_static:
            raise ValueError(
                "colocate_mem_fraction_static must be positive and no larger "
                "than mem_fraction_static"
            )
        mem_fraction_static = reserved_fraction
    max_running_requests = _positive_integer(
        (override or {}).get("max_running_requests", request_setting),
        f"gpu_profiles.{gpu_type}.max_running_requests.{model_name}",
    )
    return SGLangServingProfile(
        gpu_type=gpu_type,
        model_name=model_name,
        tensor_parallel_size=tensor_parallel_size,
        gpus_per_node=gpus_per_node,
        replicas=replicas,
        reserved_gpus=reserved_gpus,
        reserved_for=reserved_for,
        mem_fraction_static=mem_fraction_static,
        max_running_requests=max_running_requests,
        max_concurrency=replicas * max_running_requests,
    )
