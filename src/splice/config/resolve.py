"""Package defaults plus one user YAML file, with secrets read at runtime."""

import json
import os
import re
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlsplit

import yaml

MODES = {
    "evolve": "splice_joint_evolution",
    "sync": "splice_contrastive_training",
    "async": "splice_async_training",
}
_ENV = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*))?\}$")


def resource_path(relative: str) -> Path:
    return Path(str(files("splice").joinpath("resources", relative)))


def read_yaml(path) -> dict:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected a YAML mapping: {path}")
    return data


def merge(defaults, override):
    result = deepcopy(defaults)
    for key, value in override.items():
        result[key] = (
            merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else deepcopy(value)
        )
    return result


def resolve_env(value):
    if isinstance(value, dict):
        return {k: resolve_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_env(v) for v in value]
    if isinstance(value, str) and (match := _ENV.fullmatch(value)):
        name, default = match.groups()
        if name not in os.environ and default is None:
            raise ValueError(f"set environment variable {name}")
        return os.environ.get(name, default)
    return value


def redact(value):
    if isinstance(value, dict):
        return {
            k: "<redacted>"
            if any(
                word in k.casefold()
                for word in (
                    "api_key",
                    "secret",
                    "password",
                    "access_token",
                    "authorization",
                )
            )
            else redact(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value


@dataclass(frozen=True)
class ResolvedRunConfig:
    benchmark: dict
    method: dict
    model: dict
    optimizer_model: dict | None
    protocol_name: str
    protocol_options: object
    test_size: int
    test_seed: int
    test_replicates: int
    max_concurrency: int
    serving: dict
    training: dict | None = None
    tracking: dict = field(default_factory=dict)
    skill_path: str | None = None
    debug_requests: bool = False
    run_dir: str = "runs/example"
    saved_config: dict = field(default_factory=dict, repr=False)

    def to_mapping(self):
        data = asdict(self)
        data.pop("saved_config")
        data["protocol"] = {
            "name": data.pop("protocol_name"),
            **data.pop("protocol_options"),
        }
        return redact(data)


def load_settings(path: str | Path, *, mode: str | None = None, evaluation_only=False):
    from ..protocols import PROTOCOL_CONFIGS
    from ..runtime.inference import OpenAICompatibleConfig

    path = Path(path).expanduser().resolve()
    supplied = read_yaml(path)
    allowed = {
        "mode",
        "run_dir",
        "benchmark",
        "model",
        "optimizer_model",
        "method",
        "protocol",
        "evaluation",
        "serving",
        "training",
        "tracking",
        "debug_requests",
    }
    unknown = supplied.keys() - allowed
    if unknown:
        raise ValueError(f"unknown configuration keys: {', '.join(sorted(unknown))}")
    config = merge(read_yaml(resource_path("defaults.yaml")), supplied)
    mode = mode or config["mode"]
    if mode not in MODES:
        raise ValueError("mode must be evolve, sync, or async")
    benchmark_input = config["benchmark"]
    if isinstance(benchmark_input, str):
        benchmark_input = {"name": benchmark_input}
    benchmark_input = resolve_env(benchmark_input)
    name = benchmark_input.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("benchmark.name must be a nonempty dataset label")
    from ..benchmarks.registry import benchmark_names, load_benchmark_from_config
    from ..core.models import Split

    adapter = benchmark_input.get("adapter", name)
    if not isinstance(adapter, str) or not adapter.strip():
        raise ValueError("benchmark.adapter must be a built-in name or module:Class")
    builtin = adapter.casefold() in benchmark_names()
    defaults = (
        read_yaml(resource_path(f"benchmarks/{adapter.casefold()}.yaml"))
        if builtin
        else {}
    )
    benchmark = merge(defaults, benchmark_input)
    benchmark = resolve_env(benchmark)
    if not benchmark.get("split_root"):
        raise ValueError("benchmark.split_root is required")
    for key in (
        "data_root",
        "split_root",
        "official_evaluator_root",
        "task_snapshot_root",
    ):
        if benchmark.get(key) is not None:
            benchmark[key] = str(Path(benchmark[key]).expanduser().resolve())
    # Installed packages use the task files, never a development-checkout path.
    counts = {}
    if builtin and not benchmark.get("task_snapshot_root"):
        instance = load_benchmark_from_config(benchmark)
        for split in Split:
            try:
                split_file = instance._split_file(split)
            except FileNotFoundError:
                continue
            tasks = json.loads(split_file.read_text())
            counts[split.value] = len(
                tasks.get("tasks", tasks) if isinstance(tasks, dict) else tasks
            )
    else:
        instance = load_benchmark_from_config(benchmark)
        for split in Split:
            try:
                counts[split.value] = len(instance.load_tasks(split))
            except FileNotFoundError:
                continue
    benchmark["split_counts"] = counts or benchmark.get("split_counts", {})
    method = merge(read_yaml(resource_path("method.yaml")), config["method"])
    method["name"] = "splice"
    method = resolve_env(method)
    models, saved_models = {}, {}
    for role in ("model", "optimizer_model"):
        raw = deepcopy(config[role])
        if evaluation_only and role == "optimizer_model":
            models[role] = None
            saved_models[role] = raw
            continue
        credential = raw.get("api_key", "${OPENAI_API_KEY:-EMPTY}")
        if credential and not _ENV.fullmatch(str(credential)):
            raise ValueError(f"{role}.api_key must reference an environment variable")
        resolved = resolve_env(raw)
        endpoint = urlsplit(resolved["base_url"])
        if endpoint.username is not None or endpoint.password is not None:
            raise ValueError("base_url must not contain credentials; use api_key")
        if (
            endpoint.scheme not in {"http", "https"}
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError(
                "base_url must be an HTTP(S) endpoint without query or fragment"
            )
        resolved.setdefault("name", role)
        resolved["backend"] = "openai_compatible"
        OpenAICompatibleConfig.from_mapping(resolved)
        models[role] = resolved
        saved_models[role] = {**resolved, "api_key": credential}
    protocol = deepcopy(config["protocol"])
    if mode != "evolve":
        protocol = merge(configured_training_protocol(mode), protocol)
    cls = PROTOCOL_CONFIGS[MODES[mode]]
    evaluation = resolve_env(config["evaluation"])
    test_options = {f"test_{k}": int(v) for k, v in evaluation.items()}
    if set(test_options) != {"test_size", "test_seed", "test_replicates"}:
        raise ValueError("evaluation accepts size, seed, and replicates")
    accepted = {f.name for f in fields(cls)}
    if mode != "evolve":
        protocol.pop("steps", None)
        protocol.update(test_options)
    protocol = resolve_env(protocol)
    unexpected = protocol.keys() - accepted
    if unexpected:
        raise ValueError(
            f"unknown {mode} protocol fields: {', '.join(sorted(unexpected))}"
        )
    options = cls(**protocol)
    if test_options["test_size"] < 0 or test_options["test_replicates"] < 1:
        raise ValueError("evaluation size must be nonnegative and replicates positive")
    training = None
    saved_training = None
    if mode != "evolve":
        saved_training = merge(
            read_yaml(resource_path("training.yaml")), config.get("training") or {}
        )
        training = resolve_env(saved_training)
        if not evaluation_only:
            from ..runtime.training.slime.config import SlimeConfig

            values = {k: v for k, v in training.items() if k != "rollout_sampling"}
            SlimeConfig.from_mapping(values)
    serving = resolve_env(config["serving"])
    tracking = resolve_env(config["tracking"])
    debug = resolve_env(config["debug_requests"])
    if type(debug) is not bool:
        raise ValueError("debug_requests must be a YAML boolean")
    run_dir = str(Path(resolve_env(config["run_dir"])).expanduser().resolve())
    saved = {
        **config,
        "mode": mode,
        "benchmark": benchmark,
        "method": method,
        **saved_models,
        "protocol": asdict(options),
        "training": training,
        "evaluation": {
            key.removeprefix("test_"): value for key, value in test_options.items()
        },
        "serving": serving,
        "tracking": tracking,
        "debug_requests": debug,
        "run_dir": run_dir,
    }
    for key in test_options:
        saved["protocol"].pop(key, None)
    return ResolvedRunConfig(
        benchmark=benchmark,
        method=method,
        **models,
        protocol_name=MODES[mode],
        protocol_options=options,
        **test_options,
        max_concurrency=options.max_concurrency,
        serving=serving,
        training=training,
        tracking=tracking,
        debug_requests=debug,
        run_dir=run_dir,
        saved_config=saved,
    )


def configured_training_protocol(mode):
    return {
        "epochs": 1,
        "mixed_rollout": True,
        "inherit_knowledge": True,
        "refresh_guidance_each_minibatch": True,
        "reward_gap_check_interval": 1,
        "reward_gap_threshold": 0.03,
        "distillation_coefficient": 0.3,
        "min_train_batches": 3,
        "max_train_batches": 5,
        "checkpoint_interval": 10,
        "train_schedule": "epoch_shuffle",
    }
