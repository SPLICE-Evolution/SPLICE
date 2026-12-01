"""Verified complete checkpoints: latest intermediate, permanent final model."""

import fcntl
import hashlib
import json
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from ....artifacts import ArtifactStore
from ....core.serialization import to_primitive
from .identity import read_run_identity, relocate_paths


def require_available(store, checkpoint, *, training=False):
    marker = f"training/retired/{checkpoint.policy_version}.json"
    if store.exists(marker):
        paths = set(store.read_json(marker)["removed_paths"])
        requested = {checkpoint.inference_path}
        if training:
            requested.add(checkpoint.training_path)
        if paths & requested:
            raise RuntimeError(
                "checkpoint was retired; use the latest complete boundary"
            )


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_inventory(root, *, hash_model=False, prefix=""):
    """Record paths and sizes; only a final model gets content checksums."""
    root = Path(root)
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("checkpoint files must not be symlinks")
        if path.is_file() and (prefix or path != root / "manifest.json"):
            relative = Path(prefix) / path.relative_to(root)
            row = {"path": relative.as_posix(), "bytes": path.stat().st_size}
            if hash_model and relative.parts[0] in {"hf", "megatron"}:
                row["sha256"] = _file_digest(path)
            rows.append(row)
    return rows


def verify_publication(root, *, check_hashes=True):
    """Check every listed file's size and optionally its recorded checksum."""
    from ..records import PolicyCheckpoint
    from .session import _verify_checkpoint

    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    for row in manifest["files"]:
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("checkpoint manifest path escapes its directory")
        path = root / relative
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != row["bytes"]
        ):
            raise RuntimeError(
                f"retained checkpoint file missing or size mismatch: {relative}"
            )
        if check_hashes and "sha256" in row and _file_digest(path) != row["sha256"]:
            raise RuntimeError(f"retained checkpoint checksum mismatch: {relative}")
    checkpoint = PolicyCheckpoint.from_mapping(manifest["checkpoint"])
    _verify_checkpoint(
        replace(
            checkpoint,
            inference_path=str(root / "hf"),
            training_path=str(root / "megatron"),
        )
    )
    return manifest


def publication_for_run(store, manifest):
    """Validate ownership and frozen config, then rebase artifact locations."""
    identity = read_run_identity(store)
    identity = relocate_paths(identity, identity["run_root"], store.root)
    relocated = relocate_paths(manifest, manifest["run_root"], store.root)
    if any(
        relocated[key] != identity[key]
        for key in (
            "run_id",
            "run_uuid",
            "training_seed",
            "source_version",
            "configuration",
        )
    ):
        raise RuntimeError(
            "retained checkpoint belongs to another run or configuration"
        )
    return relocated


def _verify_boundary_references(store, destination, boundary, origin):
    """References in the boundary must still denote the same K-minus and state."""

    def references(value, key=""):
        if isinstance(value, dict):
            for k, v in value.items():
                yield from references(v, k)
        elif isinstance(value, list):
            for v in value:
                yield from references(v, key)
        elif isinstance(value, str) and key.endswith(("_ref", "_refs")):
            yield value

    for reference in set(references(to_primitive(boundary))):
        source = store.path(reference)
        archived = destination / "run" / source.relative_to(store.root)
        if not source.is_file() or not archived.is_file():
            raise FileExistsError(
                "retained checkpoint protocol reference is unavailable"
            )
        if source.suffix == ".json":
            same = json.loads(source.read_text()) == relocate_paths(
                json.loads(archived.read_text()), origin, store.root
            )
        else:
            same = source.read_bytes() == archived.read_bytes()
        if not same:
            raise FileExistsError("retained checkpoint protocol reference differs")


@contextmanager
def _publication_owner(directory, identity):
    """One canonical run owns the namespace and serializes publication/rotation."""
    directory.mkdir(parents=True, exist_ok=True)
    if directory.is_symlink():
        raise ValueError("checkpoint run directory must not be a symlink")
    with (directory / ".publish.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "another checkpoint publisher owns this directory"
            ) from exc
        owner = ArtifactStore(directory)
        identity = {key: identity[key] for key in ("run_id", "run_uuid")}
        if owner.exists("owner.json"):
            if owner.read_json("owner.json") != identity:
                raise FileExistsError(
                    "checkpoint directory belongs to another run; choose another run_id"
                )
        else:
            if any(path.name != ".publish.lock" for path in directory.iterdir()):
                raise FileExistsError(
                    "unbound checkpoint directory may belong to another run; choose another run_id"
                )
            owner.write_json("owner.json", identity)
        yield


def publish_checkpoint(store, checkpoint, config, boundary, *, final):
    """Publish and verify a complete immutable directory before retiring its predecessor."""
    from .session import _verify_checkpoint

    _verify_checkpoint(checkpoint)
    identity = read_run_identity(store)
    run_id = identity["run_id"]
    root = Path(config.checkpoint_root).expanduser().resolve()
    if root.is_relative_to(store.root.resolve()):
        raise ValueError("checkpoint_root must be outside the mutable run directory")
    destination = (
        root / run_id / ("final" if final else f"step_{checkpoint.optimizer_step:06d}")
    )
    state = boundary["saved_state"] if "saved_state" in boundary else boundary["state"]
    manifest = {
        "run_id": run_id,
        "run_uuid": identity["run_uuid"],
        "run_root": str(store.root.resolve()),
        "final": final,
        "optimizer_step": checkpoint.optimizer_step,
        "training_seed": identity["training_seed"],
        "source_version": config.source_version,
        "backend_revision": checkpoint.backend_revision,
        "configuration": identity["configuration"],
        "checkpoint": to_primitive(checkpoint),
        "state": to_primitive(state),
        "progress": to_primitive(boundary["progress"]),
    }
    with _publication_owner(destination.parent, identity):
        if destination.exists():
            previous = verify_publication(destination)
            relocated = publication_for_run(store, previous)
            previous_boundary = relocate_paths(
                json.loads((destination / "protocol.json").read_text()),
                previous["run_root"],
                store.root,
            )
            if {
                k: relocated[k] for k in manifest
            } != manifest or previous_boundary != to_primitive(boundary):
                raise FileExistsError(
                    "retained checkpoint identity differs; choose another run_id"
                )
            if final:
                _verify_boundary_references(
                    store, destination, boundary, previous["run_root"]
                )
                # Matching steps and policy names do not prove matching optimizer,
                # scheduler, RNG or model tensors. Compare this source to the sealed final.
                current = []
                for kind, path in (
                    ("hf", checkpoint.inference_path),
                    ("megatron", checkpoint.training_path),
                ):
                    current.extend(file_inventory(path, hash_model=True, prefix=kind))
                expected = [
                    row
                    for row in previous["files"]
                    if Path(row["path"]).parts[0] in {"hf", "megatron"}
                ]
                if sorted(current, key=lambda row: row["path"]) != sorted(
                    expected, key=lambda row: row["path"]
                ):
                    raise FileExistsError(
                        "retained final model or native optimizer state differs"
                    )
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = Path(
                tempfile.mkdtemp(prefix=".publishing-", dir=destination.parent)
            )
            try:
                shutil.copytree(checkpoint.inference_path, temporary / "hf")
                shutil.copytree(checkpoint.training_path, temporary / "megatron")

                # Protocol records include both sampling cursors, phase K/K-minus,
                # and the asynchronous mature bank. Tensor trees are copied above.
                def exclude(directory, names):
                    return {
                        name
                        for name in names
                        if name
                        in {
                            "hf",
                            "megatron",
                            "worker",
                            "wandb",
                            "cache",
                            ".cache",
                            "__pycache__",
                            "recovery_history",
                            ".recovery-source.json",
                        }
                        or name.startswith(".")
                        or name.endswith((".lock", ".log"))
                    }

                shutil.copytree(store.root, temporary / "run", ignore=exclude)
                (temporary / "protocol.json").write_text(
                    json.dumps(to_primitive(boundary), indent=2) + "\n"
                )
                (temporary / "configuration.json").write_text(
                    json.dumps(identity, indent=2) + "\n"
                )
                skill = manifest["state"].get("skill")
                (temporary / "SKILL.md").write_text(
                    "" if skill is None else skill["content"]
                )
                manifest["files"] = file_inventory(temporary, hash_model=final)
                (temporary / "manifest.json").write_text(
                    json.dumps(manifest, indent=2) + "\n"
                )
                temporary.rename(destination)
                verify_publication(destination)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
        marker = (
            "training/final/retained.json"
            if final
            else "training/recovery/retained.json"
        )
        store.write_json(
            marker,
            {"path": str(destination), "optimizer_step": checkpoint.optimizer_step},
        )
        # Only owned, already published intermediates can be retired. Final never matches.
        for older in destination.parent.glob("step_*"):
            if older == destination or not older.is_dir() or older.is_symlink():
                continue
            record = json.loads((older / "manifest.json").read_text())
            if (
                record["run_id"] == run_id
                and record["run_uuid"] == manifest["run_uuid"]
                and not record["final"]
                and record["optimizer_step"] < checkpoint.optimizer_step
            ):
                shutil.rmtree(older)
        return destination
