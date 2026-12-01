"""Materialize pinned LiveCodeBench v5/v6 temporal splits."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import quote

SOURCE_REPOSITORY = "livecodebench/code_generation_lite"
SOURCE_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
SOURCE_FILES = {
    "v5": "test5.jsonl",
    "v6": "test6.jsonl",
}
SOURCE_SHA256 = {
    "v5": "7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214",
    "v6": "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5",
}


def _load_manifest(root: Path) -> dict[str, Any]:
    path = root / "split_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("manifest_type") != "contest_partition":
        raise ValueError(f"invalid LiveCodeBench manifest: {path}")
    return dict(payload)


def _read_sources(source: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for subset, filename in SOURCE_FILES.items():
        path = source / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = hashlib.sha256()
        with path.open("rb") as binary:
            for chunk in iter(lambda: binary.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != SOURCE_SHA256[subset]:
            raise ValueError(f"LiveCodeBench source checksum mismatch: {path}")
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                row = json.loads(line)
                task_id = str(row.get("question_id") or "").strip()
                if not task_id:
                    raise ValueError(f"{path}:{line_number} has no question_id")
                if task_id in rows:
                    raise ValueError(f"duplicate LiveCodeBench task: {task_id}")
                rows[task_id] = {**row, "subset": subset}
    return rows


def _assign_splits(
    rows: dict[str, dict[str, Any]],
    manifest: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    def contest_keys(name: str) -> set[tuple[str, str]]:
        payload = manifest.get(name)
        if not isinstance(payload, list):
            raise ValueError(f"LiveCodeBench manifest has no {name}")
        return {
            (str(row["platform"]), str(row["contest_id"]))
            for row in payload
            if isinstance(row, dict)
        }

    train_contests = contest_keys("train_contests")
    val_contests = contest_keys("val_contests")
    if train_contests & val_contests:
        raise ValueError("LiveCodeBench contest splits overlap")
    ordered = sorted(
        rows.values(),
        key=lambda row: (
            str(row["contest_date"]),
            str(row["platform"]),
            str(row["contest_id"]),
            str(row["question_id"]),
        ),
    )
    splits = {
        "train": [
            row
            for row in ordered
            if (
                str(row["platform"]),
                str(row["contest_id"]),
            )
            in train_contests
        ],
        "selection": [
            row
            for row in ordered
            if (
                str(row["platform"]),
                str(row["contest_id"]),
            )
            in val_contests
        ],
        "test": [
            row
            for row in ordered
            if (
                str(row["platform"]),
                str(row["contest_id"]),
            )
            not in train_contests | val_contests
        ],
    }
    expected = dict(manifest.get("counts") or {})
    observed = {
        "train": len(splits["train"]),
        "val": len(splits["selection"]),
        "test": len(splits["test"]),
    }
    if observed != expected:
        raise ValueError(
            f"LiveCodeBench split counts changed: {observed} != {expected}"
        )
    assigned = {
        str(row["question_id"]) for split_rows in splits.values() for row in split_rows
    }
    if assigned != set(rows):
        raise ValueError("LiveCodeBench temporal split lost tasks")
    return splits


def _problem_filename(task_id: str) -> str:
    return quote(task_id, safe="._-") + ".json"


def materialize(
    *,
    source_root: str | Path,
    split_manifest_root: str | Path,
    output_root: str | Path,
    source_revision: str = SOURCE_REVISION,
) -> dict[str, Any]:
    source = Path(source_root).expanduser().resolve()
    split_root = Path(split_manifest_root).expanduser().resolve()
    output = Path(output_root).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    rows = _read_sources(source)
    split_manifest = _load_manifest(split_root)
    if split_manifest.get("source_revision") != source_revision:
        raise ValueError("LiveCodeBench source revision mismatch")
    if split_manifest.get("source_sha256") != SOURCE_SHA256:
        raise ValueError("LiveCodeBench source hashes changed")
    splits = _assign_splits(rows, split_manifest)
    staging = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    try:
        problem_root = staging / "dataset" / "problems"
        problem_root.mkdir(parents=True)
        counts = {}
        for split_name, source_rows in splits.items():
            public_rows = []
            for source_row in source_rows:
                task_id = str(source_row["question_id"])
                subset = str(source_row["subset"])
                filename = _problem_filename(task_id)
                (problem_root / filename).write_text(
                    json.dumps(
                        source_row,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n",
                    encoding="utf-8",
                )
                public_rows.append(
                    {
                        "id": task_id,
                        "question_id": task_id,
                        "question_title": source_row["question_title"],
                        "question_content": source_row["question_content"],
                        "platform": source_row["platform"],
                        "contest_id": source_row["contest_id"],
                        "contest_date": source_row["contest_date"],
                        "starter_code": source_row["starter_code"],
                        "difficulty": source_row["difficulty"],
                        "subset": subset,
                        "problem_file": f"problems/{filename}",
                    }
                )
            destination = staging / "splits" / split_name
            destination.mkdir(parents=True)
            (destination / "items.json").write_text(
                json.dumps(
                    public_rows,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            counts[split_name] = len(public_rows)
        manifest = {
            "schema": "splice.materialized-benchmark.v1",
            "name": "livecodebench",
            "variant": "code_generation_lite-v5-plus-v6",
            "version": source_revision,
            "source_repository": SOURCE_REPOSITORY,
            "source_files": SOURCE_FILES,
            "source_sha256": SOURCE_SHA256,
            "protocol": {
                "source": "fine-grained v5 and v6 increments combined",
                "split": "contest-disjoint 20/10/70",
            },
            "data_root": "dataset",
            "split_root": "splits",
            "split_counts": counts,
            "task_count": sum(counts.values()),
        }
        (staging / "benchmark.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest
