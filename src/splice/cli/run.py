"""Run and resume using the same saved configuration and complete boundaries."""

import fcntl
import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import yaml

from .. import __version__
from ..artifacts import ArtifactStore
from ..config import load_settings
from ..core.models import Split
from ..core.serialization import method_state_from_dict, to_primitive
from ..methods.splice.document import files_from_skill
from ..protocols import (
    SpliceAsyncTraining,
    SpliceContrastiveTraining,
    SpliceJointEvolution,
    StaticEvaluation,
)
from ..runtime.factory import build_composition

PROTOCOLS = {
    "splice_joint_evolution": SpliceJointEvolution,
    "splice_contrastive_training": SpliceContrastiveTraining,
    "splice_async_training": SpliceAsyncTraining,
}


@contextmanager
def run_lock(root):
    with (root / ".run.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("this run already has an active process") from exc
        yield


def run(args):
    settings = load_settings(
        args.config, mode="evolve" if args.command == "evolve" else None
    )
    if args.command == "train" and settings.protocol_name == "splice_joint_evolution":
        raise ValueError("training config needs mode: sync or mode: async")
    root = (args.run_dir or Path(settings.run_dir)).expanduser().resolve()
    if args.dry_run:
        print(json.dumps({**settings.to_mapping(), "run_dir": str(root)}, indent=2))
        return 0
    root.mkdir(parents=True, exist_ok=False)
    store = ArtifactStore(root)
    settings = freeze_inputs(settings, store)
    store.write_text(
        "run_config.yaml", yaml.safe_dump(settings.saved_config, sort_keys=False)
    )
    store.write_json("resolved_config.json", settings.to_mapping())
    store.write_json(
        "run_manifest.json",
        {
            "run_id": root.name,
            "source": {"package": "splice-agents", "version": __version__},
        },
    )
    with run_lock(root):
        return execute(settings, store)


def freeze_inputs(settings, store):
    """Save task lists once so later data preparation cannot change this run."""
    from ..benchmarks.base import JsonSplitBenchmark
    from ..benchmarks.registry import load_benchmark_from_config

    benchmark = load_benchmark_from_config(settings.benchmark)
    raw_splits = isinstance(benchmark, JsonSplitBenchmark)
    for split in Split:
        try:
            if raw_splits:
                source = benchmark._split_file(split)
            else:
                tasks = benchmark.load_tasks(split)
        except FileNotFoundError:
            if split is Split.TEST and not settings.test_size:
                continue
            raise
        if raw_splits:
            store.write_text(
                f"inputs/splits/{split.value}/items.json",
                source.read_text(encoding="utf-8"),
            )
        else:
            if any(task.split != split for task in tasks):
                raise ValueError("benchmark task belongs to a different split")
            store.write_json(f"inputs/tasks/{split.value}/items.json", tasks)
    frozen = {
        **settings.benchmark,
        "split_root" if raw_splits else "task_snapshot_root": str(
            store.path("inputs/splits" if raw_splits else "inputs/tasks")
        ),
    }
    saved = {**settings.saved_config, "benchmark": frozen, "run_dir": str(store.root)}
    return replace(
        settings, benchmark=frozen, saved_config=saved, run_dir=str(store.root)
    )


def resume(args):
    root = args.run_dir.expanduser().resolve(strict=True)
    store = ArtifactStore(root)
    with run_lock(root):
        if store.exists("training/run.json"):
            from ..runtime.training.slime.recovery import relocate_run

            relocate_run(store)
        if store.exists(".recovery-source.json"):
            from ..runtime.training.slime.recovery import recover_in_place

            recover_in_place(store)
        if (
            store.exists("summary.json")
            and store.read_json("summary.json")["status"] == "completed"
        ):
            verify_final_model(store, store.read_json("summary.json"))
            print(f"Already complete: {root}")
            return 0
        settings = load_settings(root / "run_config.yaml")
        return execute(settings, store)


def verify_final_model(store, summary):
    """A completed training run still needs its retained final model."""
    if summary["protocol"] == "splice_joint_evolution":
        return
    from ..runtime.training.slime.retention import (
        publication_for_run,
        verify_publication,
    )

    manifest = publication_for_run(
        store,
        verify_publication(
            store.read_json("training/final/retained.json")["path"], check_hashes=False
        ),
    )
    if not manifest["final"] or manifest["state"] != summary["final_state"]:
        raise RuntimeError(
            "retained final checkpoint does not match this run's final state"
        )


def _check_score(score, size, replicates):
    if score.task_count != size or score.attempt_count != size * replicates:
        raise RuntimeError(
            f"incomplete evaluation: {score.task_count}/{size} tasks, {score.attempt_count}/{size * replicates} attempts"
        )


def execute(settings, store):
    from ..runtime.tracking import RunTracker, TrackingConfig

    composition = None
    tracker = None
    exit_code = 1
    store.write_json("status.json", {"status": "running"})
    try:
        composition = build_composition(resolved=settings, run_root=store.root)
        options = dict(
            benchmark=composition.benchmark,
            method=composition.method,
            store=store,
            config=settings.protocol_options,
        )
        training = settings.protocol_name != "splice_joint_evolution"
        if training:
            tracker = RunTracker(
                store=store,
                run_id=store.root.name,
                config=TrackingConfig(**settings.tracking),
                run_config=settings.to_mapping(),
            )
            options.update(
                tracker=tracker, teacher_benchmark=composition.teacher_benchmark
            )
        state, history = PROTOCOLS[settings.protocol_name](**options).run(
            initial=composition.initial_state
        )
        score = None
        conditions = None
        if settings.test_size:
            if training:
                conditions = store.read_json("test/final_conditions.json")
                from ..core.models import AggregateScore

                for condition in conditions["conditions"].values():
                    _check_score(
                        AggregateScore(**condition["score"]),
                        settings.test_size,
                        settings.test_replicates,
                    )
            else:
                score = StaticEvaluation(
                    benchmark=composition.benchmark,
                    method=composition.method,
                    store=store,
                ).run(
                    state=state,
                    split=Split.TEST,
                    size=settings.test_size,
                    seed=settings.test_seed,
                    replicate_count=settings.test_replicates,
                    max_concurrency=settings.max_concurrency,
                )
                _check_score(score, settings.test_size, settings.test_replicates)
        for name, content in files_from_skill(state.skill).items():
            store.write_text(f"final/knowledge/{name}", content)
        summary = {
            "status": "completed",
            "benchmark": settings.benchmark["name"],
            "protocol": settings.protocol_name,
            "final_state": state,
            "steps_completed": len(history),
            "test_score": score,
            "test_conditions": conditions,
        }
        store.write_json("summary.json", summary)
        store.write_json("status.json", {"status": "completed"})
        print(
            json.dumps(
                {
                    "status": "completed",
                    "run_dir": str(store.root),
                    "steps_completed": len(history),
                    "knowledge": str(store.path("final/knowledge/SKILL.md")),
                    "test_score": to_primitive(score),
                },
                indent=2,
            )
        )
        exit_code = 0
        return 0
    except BaseException as exc:
        store.write_json(
            "status.json",
            {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)},
        )
        raise
    finally:
        try:
            if tracker is not None:
                tracker.close(exit_code=exit_code)
        finally:
            if composition is not None and composition.training_session is not None:
                composition.training_session.close()


def evaluate(args):
    root = args.run_dir.expanduser().resolve(strict=True)
    store = ArtifactStore(root)
    if args.size < 0 or args.replicates < 1:
        raise ValueError("size must be nonnegative and replicates positive")
    output = (
        (args.output_dir or root / "evaluations" / f"{args.split}-seed{args.seed}")
        .expanduser()
        .resolve()
    )
    with run_lock(root):
        if store.exists("training/run.json"):
            from ..runtime.training.slime.recovery import relocate_run

            relocate_run(store)
        settings = load_settings(root / "run_config.yaml", evaluation_only=True)
        summary = store.read_json("summary.json")
        verify_final_model(store, summary)
        state = method_state_from_dict(summary["final_state"])
        output.mkdir(parents=True, exist_ok=False)
        composition = build_composition(
            resolved=settings, run_root=root, evaluation_only=True
        )
        try:
            if composition.training_session is not None:
                composition.method.activate(state)
            count = args.size or len(
                composition.benchmark.load_tasks(Split(args.split))
            )
            score = StaticEvaluation(
                benchmark=composition.benchmark,
                method=composition.method,
                store=ArtifactStore(output),
            ).run(
                state=state,
                split=Split(args.split),
                size=args.size,
                seed=args.seed,
                replicate_count=args.replicates,
                max_concurrency=settings.max_concurrency,
            )
            _check_score(score, count, args.replicates)
            print(
                json.dumps(
                    {"output_dir": str(output), "score": to_primitive(score)}, indent=2
                )
            )
            return 0
        finally:
            if composition.training_session is not None:
                composition.training_session.close()
