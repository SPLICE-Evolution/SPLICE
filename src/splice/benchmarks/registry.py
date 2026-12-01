"""Built-in adapters and explicitly configured, importable benchmark extensions."""

from __future__ import annotations

from dataclasses import replace
from importlib import import_module
from pathlib import Path

from .base import Benchmark, EpisodeExecutor

_BENCHMARKS = {
    "spreadsheetbench": (
        "splice.benchmarks.spreadsheetbench.plugin",
        "SpreadsheetBench",
    ),
    "webshop": (
        "splice.benchmarks.webshop.plugin",
        "WebShop",
    ),
    "livecodebench": (
        "splice.benchmarks.livecodebench.plugin",
        "LiveCodeBench",
    ),
    "livemathematicianbench": (
        "splice.benchmarks.livemathematicianbench.plugin",
        "LiveMathematicianBench",
    ),
}


def benchmark_names() -> tuple[str, ...]:
    return tuple(_BENCHMARKS)


def import_component(reference: str):
    """Import an installed/local component; never fetch or install plugin code."""
    if not isinstance(reference, str) or reference.count(":") != 1:
        raise ValueError("component must use module:attribute syntax")
    module_name, attribute = reference.split(":")
    if not module_name or not attribute:
        raise ValueError("component must use module:attribute syntax")
    component = import_module(module_name)
    for name in attribute.split("."):
        component = getattr(component, name)
    return component


def load_benchmark(
    name: str,
    *,
    split_root: str | Path,
    data_root: str | Path | None = None,
    executor: EpisodeExecutor | None = None,
    adapter: str | None = None,
    task_snapshot_root: str | Path | None = None,
) -> Benchmark:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("benchmark.name must be a nonempty dataset label")
    selector = adapter or name
    if not isinstance(selector, str):
        raise ValueError("benchmark.adapter must be a built-in name or module:Class")
    builtin = _BENCHMARKS.get(selector.casefold())
    if builtin is not None:
        benchmark_class = getattr(import_module(builtin[0]), builtin[1])
    else:
        benchmark_class = import_component(selector)
    if not isinstance(benchmark_class, type) or not issubclass(
        benchmark_class, Benchmark
    ):
        raise TypeError("benchmark.adapter must identify a Benchmark subclass")
    benchmark = benchmark_class(
        split_root=split_root,
        data_root=data_root,
        executor=executor,
    )
    benchmark.name = name.casefold() if adapter is None and builtin else name
    feedback_adapter = next(
        (
            key
            for key, identity in _BENCHMARKS.items()
            if identity == (benchmark_class.__module__, benchmark_class.__name__)
        ),
        selector,
    )
    project = benchmark.project_evidence

    def project_evidence(result):
        row = project(result)
        return replace(
            row, metadata={**row.metadata, "benchmark_adapter": feedback_adapter}
        )

    benchmark.project_evidence = project_evidence
    if task_snapshot_root is not None:
        from .snapshots import bind_task_snapshot

        bind_task_snapshot(benchmark, task_snapshot_root)
    return benchmark


def load_benchmark_from_config(config, *, executor=None) -> Benchmark:
    return load_benchmark(
        config["name"],
        adapter=config.get("adapter"),
        split_root=config["split_root"],
        data_root=config.get("data_root"),
        executor=executor,
        task_snapshot_root=config.get("task_snapshot_root"),
    )
