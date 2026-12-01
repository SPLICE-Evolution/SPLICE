"""Continue from a verified complete boundary in a fresh run directory."""

import json
import re
import shutil
import tempfile
from pathlib import Path

import yaml

from ....artifacts import ArtifactStore
from ....core.serialization import to_primitive
from .identity import RUN_RECORD, read_run_identity, relocate_paths
from .retention import publication_for_run, verify_publication
from .session import _verify_checkpoint


def owned_snapshot(store, path):
    path = Path(path)
    base = store.path("training/snapshots").resolve()
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError("checkpoint retention refuses symlink or relative paths")
    parts = path.relative_to(base).parts
    if (
        len(parts) != 2
        or not re.fullmatch(r"step_\d{4,}", parts[0])
        or parts[1] not in {"hf", "megatron"}
    ):
        raise ValueError("expected a run-owned snapshot weight tree")
    return path


def retain_snapshot(store, checkpoint):
    """Retire local intermediate tensors only after durable publication succeeds."""
    _verify_checkpoint(checkpoint)
    latest = store.read_json("training/recovery/latest.json")
    if latest["checkpoint"] != to_primitive(checkpoint):
        raise RuntimeError("checkpoint does not match the committed protocol boundary")
    published = publication_for_run(
        store,
        verify_publication(
            store.read_json("training/recovery/retained.json")["path"],
            check_hashes=False,
        ),
    )
    if published["checkpoint"] != to_primitive(checkpoint):
        raise RuntimeError("latest checkpoint has not been durably published")
    protected = {
        owned_snapshot(store, p)
        for p in (checkpoint.inference_path, checkpoint.training_path)
    }
    if store.exists("training/final/retained.json"):
        final = publication_for_run(
            store,
            verify_publication(
                store.read_json("training/final/retained.json")["path"],
                check_hashes=False,
            ),
        )
        protected.update(
            Path(final["checkpoint"][key])
            for key in ("inference_path", "training_path")
        )
    for result in store.path("training/snapshots").glob("step_*/result.json"):
        old = json.loads(result.read_text())
        if old["optimizer_step"] >= checkpoint.optimizer_step:
            continue
        paths = [
            owned_snapshot(store, old[key])
            for key in ("inference_path", "training_path")
        ]
        if any(path in protected for path in paths):
            continue
        for path in paths:
            if path.exists():
                shutil.rmtree(path)
        store.write_json(
            f"training/retired/{old['policy_version']}.json",
            {"removed_paths": [str(path) for path in paths]},
        )


def relocate_run(store, *, origin=None, destination=None):
    """Rebase copied run records, preserving model bytes and scientific text.

    Write the identity last so an interrupted relocation can safely be retried.
    The caller owns the run lock or an unpublished restoration directory.
    """
    identity = read_run_identity(store)
    origin = identity["run_root"] if origin is None else str(origin)
    destination = store.root if destination is None else Path(destination)
    if origin == str(destination):
        return
    for path in sorted(store.root.rglob("*.json")):
        relative = path.relative_to(store.root)
        if relative.as_posix() == RUN_RECORD or any(
            part in {"hf", "megatron", "recovery_history"} for part in relative.parts
        ):
            continue
        value = json.loads(path.read_text())
        relocated = relocate_paths(value, origin, destination)
        if relocated != value:
            store.write_json(relative.as_posix(), relocated)
    if store.exists("run_config.yaml"):
        settings = yaml.safe_load(store.path("run_config.yaml").read_text())
        store.write_text(
            "run_config.yaml",
            yaml.safe_dump(
                relocate_paths(settings, origin, destination), sort_keys=False
            ),
        )
    store.write_json(RUN_RECORD, relocate_paths(identity, origin, destination))


def restore_checkpoint(publication, destination, *, _logical_root=None):
    """Restore complete model, optimizer, RNG, cursors and knowledge, never the base.

    The source remains immutable. The destination must be absent, so work after
    the saved boundary remains available in the old run directory.
    """
    publication = Path(publication).resolve()
    manifest = verify_publication(publication, check_hashes=False)
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("restore requires a fresh destination")
    logical_root = (
        destination if _logical_root is None else Path(_logical_root).resolve()
    )
    origin = manifest["run_root"]
    boundary = json.loads((publication / "protocol.json").read_text())

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".restoring-", dir=destination.parent))
    try:
        shutil.copytree(publication / "run", temporary, dirs_exist_ok=True)
        for kind, key in (("hf", "inference_path"), ("megatron", "training_path")):
            relative = Path(manifest["checkpoint"][key]).relative_to(origin)
            shutil.copytree(publication / kind, temporary / relative)
        store = ArtifactStore(temporary)
        publication_for_run(store, manifest)
        relocate_run(store, origin=origin, destination=logical_root)
        restored = relocate_paths(boundary, origin, logical_root)
        store.write_json("training/recovery/latest.json", restored)
        store.write_json(
            "adaptive/progress.json",
            {"state": restored["state"], **restored["progress"]},
        )
        store.write_json("training/latest_state.json", restored["state"])
        if "async" in restored["progress"]:
            store.write_json("background/progress.json", restored["progress"]["async"])
        marker = (
            "training/final/retained.json"
            if manifest["final"]
            else "training/recovery/retained.json"
        )
        store.write_json(
            marker,
            {"path": str(publication), "optimizer_step": manifest["optimizer_step"]},
        )
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return manifest


def recover_in_place(store):
    """Resume the sealed boundary and retain later, uncommitted evidence separately."""
    if store.exists("training/final/retained.json"):
        publication_for_run(
            store,
            verify_publication(
                store.read_json("training/final/retained.json")["path"],
                check_hashes=False,
            ),
        )
        return
    journal = ".recovery-source.json"
    if store.exists(journal):
        source = store.read_json(journal)["path"]
    elif store.exists("training/recovery/retained.json"):
        source = store.read_json("training/recovery/retained.json")["path"]
        store.write_json(
            journal, {"path": source, "identity": read_run_identity(store)}
        )
    elif store.path("training/updates").exists():
        raise RuntimeError(
            "no complete recovery checkpoint exists; refusing a base-model restart"
        )
    else:
        return
    manifest = verify_publication(source, check_hashes=False)
    publication_for_run(store, manifest)
    history_root = store.path("recovery_history")
    history_root.mkdir(exist_ok=True)
    attempt = 1 + max(
        (int(p.name.removeprefix("attempt_")) for p in history_root.glob("attempt_*")),
        default=0,
    )
    history = history_root / f"attempt_{attempt:04d}"
    # Materialize and verify the replacement before touching the current run.
    staging_parent = Path(tempfile.mkdtemp(prefix=".resume-", dir=store.root.parent))
    try:
        staging = staging_parent / "run"
        restore_checkpoint(source, staging, _logical_root=store.root)
        history.mkdir()
        for entry in list(store.root.iterdir()):
            if entry.name.endswith(".lock") or entry.name in {
                journal,
                "recovery_history",
            }:
                continue
            shutil.move(str(entry), history / entry.name)
        for entry in staging.iterdir():
            shutil.move(str(entry), store.root / entry.name)
        store.write_json(
            "training/recovery/retained.json",
            {"path": source, "optimizer_step": manifest["optimizer_step"]},
        )
        # The verified replacement and durable publication now protect all tensors.
        # Keep late trajectories/errors, but no duplicate intermediate model copies.
        for path in history.glob("training/snapshots/step_*/*"):
            if (
                path.name in {"hf", "megatron"}
                and path.is_dir()
                and not path.is_symlink()
            ):
                shutil.rmtree(path)
        store.path(journal).unlink()
    finally:
        shutil.rmtree(staging_parent)
