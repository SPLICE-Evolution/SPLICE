"""Shared validation for repository-pinned benchmark splits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SPLIT_DIRECTORIES = {
    "train": ("train",),
    "selection": ("selection", "val", "validation"),
    "test": ("test",),
}
IDENTITY_KEYS = (
    "id",
    "uid",
    "task_id",
    "instance_id",
    "session_id",
)


def item_identity(row: dict[str, Any]) -> str:
    for key in IDENTITY_KEYS:
        value = str(row.get(key) or "").strip()
        if value:
            return value
    raise ValueError(f"split item has no identity: {row}")


def load_split_rows(
    split_manifest_root: str | Path,
) -> dict[str, list[dict[str, Any]]]:
    root = Path(split_manifest_root).expanduser().resolve(strict=True)
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    all_ids: list[str] = []
    for split_name, candidates in SPLIT_DIRECTORIES.items():
        source = next(
            (
                root / candidate / "items.json"
                for candidate in candidates
                if (root / candidate / "items.json").is_file()
            ),
            None,
        )
        if source is None:
            raise FileNotFoundError(f"split manifest lacks {split_name}: {root}")
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"split must be a JSON array: {source}")
        rows = []
        split_ids = []
        for raw in payload:
            if not isinstance(raw, dict):
                raise ValueError(f"split item must be an object: {source}")
            row = dict(raw)
            split_ids.append(item_identity(row))
            rows.append(row)
        if len(split_ids) != len(set(split_ids)):
            raise ValueError(f"duplicate task identity inside {split_name}: {root}")
        rows_by_split[split_name] = rows
        all_ids.extend(split_ids)
    if len(all_ids) != len(set(all_ids)):
        raise ValueError(f"task identity occurs in multiple splits: {root}")
    _validate_declared_counts(root, rows_by_split)
    return rows_by_split


def load_split_assignment(
    split_manifest_root: str | Path,
) -> dict[str, list[str]]:
    return {
        split_name: [item_identity(row) for row in rows]
        for split_name, rows in load_split_rows(split_manifest_root).items()
    }


def load_split_counts(
    split_manifest_root: str | Path,
) -> dict[str, int]:
    root = Path(split_manifest_root).expanduser().resolve(strict=True)
    if any(
        (root / candidate / "items.json").is_file()
        for candidates in SPLIT_DIRECTORIES.values()
        for candidate in candidates
    ):
        return {
            split_name: len(rows) for split_name, rows in load_split_rows(root).items()
        }
    path = root / "split_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"split manifest has no item lists or metadata: {root}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    declared = manifest.get("counts")
    if not isinstance(declared, dict):
        raise ValueError(f"split manifest has no counts object: {path}")
    if manifest.get("manifest_type") == "contest_partition":
        train = _contest_keys(manifest.get("train_contests"), path)
        selection = _contest_keys(
            manifest.get("val_contests"),
            path,
        )
        if train & selection:
            raise ValueError(f"contest partition overlaps: {path}")
    return _normalized_counts(declared)


def _contest_keys(
    payload: object,
    path: Path,
) -> set[tuple[str, str]]:
    if not isinstance(payload, list):
        raise ValueError(f"contest partition is incomplete: {path}")
    keys = {
        (str(row.get("platform") or ""), str(row.get("contest_id") or ""))
        for row in payload
        if isinstance(row, dict)
    }
    if len(keys) != len(payload) or any(not all(key) for key in keys):
        raise ValueError(f"contest partition contains invalid rows: {path}")
    return keys


def _normalized_counts(declared: dict[str, Any]) -> dict[str, int]:
    return {
        "train": int(declared.get("train", -1)),
        "selection": int(
            declared.get(
                "selection",
                declared.get("val", declared.get("validation", -1)),
            )
        ),
        "test": int(declared.get("test", -1)),
    }


def _validate_declared_counts(
    root: Path,
    rows_by_split: dict[str, list[dict[str, Any]]],
) -> None:
    path = root / "split_manifest.json"
    if not path.is_file():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    declared = manifest.get("counts")
    if not isinstance(declared, dict):
        raise ValueError(f"split manifest has no counts object: {path}")
    normalized = _normalized_counts(declared)
    observed = {split_name: len(rows) for split_name, rows in rows_by_split.items()}
    if normalized != observed:
        raise ValueError(
            f"declared split counts {normalized} do not match "
            f"observed counts {observed}: {path}"
        )
