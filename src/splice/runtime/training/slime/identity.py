"""Persistent run ownership and relocation of run-local artifact paths."""

import fcntl
from pathlib import Path
from uuid import UUID, uuid4

from ....core.serialization import to_primitive

RUN_RECORD = "training/run.json"


def validate_run_identity(identity):
    if (
        not isinstance(identity, dict)
        or not {"run_id", "run_uuid", "run_root"} <= identity.keys()
    ):
        raise ValueError(
            "run metadata lacks a persistent identity; cannot establish checkpoint ownership"
        )
    run_id = identity["run_id"]
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("run_id must be a semantic directory name")
    if str(UUID(identity["run_uuid"])) != identity["run_uuid"]:
        raise ValueError("run_uuid must be a canonical UUID")
    if not Path(identity["run_root"]).is_absolute():
        raise ValueError("run_root must record the absolute artifact location")
    return identity


def read_run_identity(store):
    # An interrupted in-place recovery can temporarily have moved training/ to
    # recovery_history. Its journal retains ownership until restoration finishes.
    if not store.exists(RUN_RECORD) and store.exists(".recovery-source.json"):
        return validate_run_identity(
            store.read_json(".recovery-source.json")["identity"]
        )
    return validate_run_identity(store.read_json(RUN_RECORD))


def ensure_run_identity(store, identity):
    """Create ownership once; reopening keeps the original identity and config.

    The human-readable run_id names the publication directory. The random UUID
    distinguishes independent runs, including runs with the same directory name.
    Copying a complete run preserves its identity; starting a new run creates one.
    """
    with store.path(".identity.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if store.exists(RUN_RECORD) or store.exists(".recovery-source.json"):
            return read_run_identity(store)
        record = validate_run_identity(
            {
                **to_primitive(identity),
                "run_uuid": str(uuid4()),
                "run_root": str(store.root),
            }
        )
        store.write_json(RUN_RECORD, record)
        return record


def relocate_paths(value, origin, destination, *, key=""):
    """Rebase path fields only; knowledge, prompts and other text stay exact."""
    origin, destination = str(origin), str(destination)
    if isinstance(value, dict):
        return {
            k: relocate_paths(v, origin, destination, key=k) for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [relocate_paths(v, origin, destination, key=key) for v in value]
    path_field = key in {
        "path",
        "paths",
        "root",
        "roots",
        "python",
        "source_checkpoint",
        "model_args",
    } or key.endswith(
        ("_path", "_paths", "_root", "_roots", "_dir", "_dirs", "_ref", "_refs")
    )
    if (
        path_field
        and isinstance(value, str)
        and (value == origin or value.startswith(origin + "/"))
    ):
        return destination + value[len(origin) :]
    return value
