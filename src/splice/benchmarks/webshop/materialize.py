"""Materialize the repository-pinned WebShop session protocol."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from ..split_manifest import load_split_rows


def materialize(
    *,
    output_root: str | Path,
    split_manifest_root: str | Path,
) -> dict[str, object]:
    output = Path(output_root).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    rows_by_split = load_split_rows(split_manifest_root)
    staging = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    try:
        counts = {}
        for split_name, rows in rows_by_split.items():
            destination = staging / "splits" / split_name
            destination.mkdir(parents=True)
            normalized = [_normalize_row(row, split_name=split_name) for row in rows]
            (destination / "items.json").write_text(
                json.dumps(
                    normalized,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            counts[split_name] = len(normalized)
        manifest = {
            "schema": "splice.materialized-benchmark.v1",
            "name": "webshop",
            "source_repository": "princeton-nlp/WebShop",
            "split_root": "splits",
            "split_counts": counts,
        }
        (staging / "benchmark.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def _normalize_row(
    row: dict[str, Any],
    *,
    split_name: str,
) -> dict[str, Any]:
    session = str(row.get("session_id") or row.get("id") or "").strip()
    if not session:
        raise ValueError(f"WebShop {split_name} item lacks session ID")
    return {
        **row,
        "id": session,
        "session_id": session,
        "task_type": str(row.get("task_type") or "shopping"),
    }
