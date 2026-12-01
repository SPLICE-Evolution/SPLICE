"""Materialize SpreadsheetBench Verified-400 from the official archive."""

from __future__ import annotations

import json
import os
import shutil
import tarfile
from pathlib import Path
from typing import Any

SOURCE_REVISION = "ab0b742b0fc95b946f212d80ac7771b5531272e4"
VERSION = "verified-400-ab0b742b"
EXPECTED_COUNTS = {
    "train": 80,
    "selection": 40,
    "test": 280,
}


def _safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True)
    root = destination.resolve()
    with tarfile.open(archive) as bundle:
        for member in bundle.getmembers():
            target = (destination / member.name).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"archive member escapes destination: {member.name}")
            if member.issym() or member.islnk():
                raise ValueError(f"archive contains a link: {member.name}")
        bundle.extractall(destination, filter="data")


def _json_rows(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        try:
            payload = [json.loads(line) for line in text.splitlines() if line.strip()]
        except json.JSONDecodeError:
            return []
    if isinstance(payload, dict):
        payload = payload.get("data") or payload.get("items") or []
    if not isinstance(payload, list):
        return []
    return [dict(row) for row in payload if isinstance(row, dict)]


def _source_rows(root: Path) -> dict[str, dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    paths = (*root.rglob("*.json"), *root.rglob("*.jsonl"))
    for path in paths:
        rows = _json_rows(path)
        candidate = {
            str(row.get("id")): row
            for row in rows
            if str(row.get("id") or "").strip()
            and str(row.get("instruction") or "").strip()
        }
        if len(candidate) > len(best):
            best = candidate
    if len(best) < sum(EXPECTED_COUNTS.values()):
        raise ValueError(
            "could not locate complete SpreadsheetBench metadata; "
            f"found {len(best)} instructed rows"
        )
    return best


def _manifest_rows(
    split_root: Path,
    split_name: str,
) -> list[dict[str, Any]]:
    source_name = "val" if split_name == "selection" else split_name
    rows = _json_rows(split_root / source_name / "items.json")
    ids = [str(row.get("id") or "") for row in rows]
    if (
        len(ids) != EXPECTED_COUNTS[split_name]
        or any(not value for value in ids)
        or len(ids) != len(set(ids))
    ):
        raise ValueError(f"invalid SpreadsheetBench {split_name} split")
    return rows


def _case_pairs(
    task_dir: Path,
) -> list[tuple[str, Path, Path]]:
    pairs = []
    for initial_suffix, golden_suffix in (
        ("_input.xlsx", "_answer.xlsx"),
        ("_init.xlsx", "_golden.xlsx"),
    ):
        for initial in sorted(task_dir.glob(f"*{initial_suffix}")):
            case_id = initial.name.split("_", 1)[0]
            golden = initial.with_name(
                initial.name.replace(initial_suffix, golden_suffix)
            )
            if not golden.is_file():
                candidates = sorted(task_dir.glob(f"{case_id}_*{golden_suffix}"))
                if len(candidates) == 1:
                    golden = candidates[0]
            if golden.is_file():
                pairs.append((case_id, initial, golden))
    if not pairs:
        initial = task_dir / "initial.xlsx"
        golden = task_dir / "golden.xlsx"
        if initial.is_file() and golden.is_file():
            pairs.append(("1", initial, golden))
    return pairs


def _task_dir(
    source_root: Path,
    row: dict[str, Any],
    task_id: str,
) -> Path:
    relative = Path(str(row.get("spreadsheet_path") or f"spreadsheet/{task_id}"))
    candidates = [source_root / relative]
    candidates.extend(path for path in source_root.rglob(task_id) if path.is_dir())
    valid = [
        path.resolve() for path in candidates if path.is_dir() and _case_pairs(path)
    ]
    unique = list(dict.fromkeys(valid))
    if len(unique) != 1:
        raise ValueError(f"task {task_id} has {len(unique)} workbook directories")
    return unique[0]


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def materialize(
    *,
    source_archive: str | Path,
    split_manifest_root: str | Path,
    output_root: str | Path,
) -> dict[str, Any]:
    archive = Path(source_archive).expanduser().resolve(strict=True)
    split_root = Path(split_manifest_root).expanduser().resolve(strict=True)
    output = Path(output_root).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    staging = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    source_root = staging / "source"
    try:
        _safe_extract(archive, source_root)
        metadata = _source_rows(source_root)
        seen: set[str] = set()
        counts = {}
        for split_name in ("train", "selection", "test"):
            manifest_rows = _manifest_rows(split_root, split_name)
            materialized = []
            for split_row in manifest_rows:
                task_id = str(split_row["id"])
                if task_id in seen:
                    raise ValueError(f"task {task_id} occurs in multiple splits")
                seen.add(task_id)
                if task_id not in metadata:
                    raise ValueError(f"task {task_id} is absent from source metadata")
                row = {**metadata[task_id], **split_row}
                source_task = _task_dir(source_root, row, task_id)
                destination = staging / "data" / "workbooks" / task_id
                destination.mkdir(parents=True)
                for case_id, initial, golden in _case_pairs(source_task):
                    shutil.copy2(
                        initial,
                        destination / f"{case_id}_{task_id}_init.xlsx",
                    )
                    shutil.copy2(
                        golden,
                        destination / f"{case_id}_{task_id}_golden.xlsx",
                    )
                row["id"] = task_id
                row["spreadsheet_path"] = f"workbooks/{task_id}"
                materialized.append(row)
            _write_json(
                staging / "splits" / split_name / "items.json",
                materialized,
            )
            counts[split_name] = len(materialized)
        shutil.rmtree(source_root)
        manifest = {
            "schema": "splice.materialized-benchmark.v1",
            "name": "spreadsheetbench",
            "variant": "Verified-400",
            "version": VERSION,
            "data_root": "data",
            "split_root": "splits",
            "split_counts": counts,
            "source": {
                "repository": "KAKA22/SpreadsheetBench",
                "revision": SOURCE_REVISION,
                "file": "spreadsheetbench_verified_400.tar.gz",
            },
        }
        _write_json(staging / "benchmark.json", manifest)
        output.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest
