"""Materialize pinned LiveMathematicianBench v7 March-June splits."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from pathlib import Path
from typing import Any

SOURCE_REPOSITORY = "LiveMathematicianBench/LiveMathematicianBench"
SOURCE_REVISION = "6f53c5ff7227633ea954b2847cd590314d582047"
SOURCE_FILES = {
    "202603": "qa_202603_final.json",
    "202604": "qa_202604_final.json",
    "202605": "qa_202605_final.json",
    "202606": "qa_202606_final.json",
}
SOURCE_SHA256 = {
    "202603": ("b6aa0adc098ef385e886e30398274b1caff607b2452d2e355dafec684a5e5693"),
    "202604": ("fa71f353fced4d5b89ac8e41ae9738380c5fe4ce250007e312b3a32d734b93c7"),
    "202605": ("35f23e5cde952dc8d5e1637b7aebf84391323777ecbf1ae7c941bba6d39a1cf1"),
    "202606": ("1496487794684083546590549aea55f85298fefd55b7bb8a473808f4fee8b5f8"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(path: Path) -> dict[str, Any]:
    manifest_path = path / "split_manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("manifest_type") != "seeded_month_stratified_partition":
        raise ValueError(f"invalid LiveMathematicianBench manifest: {manifest_path}")
    if payload.get("source_revision") != SOURCE_REVISION:
        raise ValueError("LiveMathematicianBench source revision mismatch")
    if payload.get("source_sha256") != SOURCE_SHA256:
        raise ValueError("LiveMathematicianBench source hashes changed")
    return dict(payload)


def _load_sources(source: Path) -> dict[str, list[dict[str, Any]]]:
    result = {}
    for month, filename in SOURCE_FILES.items():
        path = source / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        observed = _sha256(path)
        if observed != SOURCE_SHA256[month]:
            raise ValueError(f"LiveMathematicianBench source checksum mismatch: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"source file is not a JSON array: {path}")
        result[month] = [dict(row) for row in payload]
    return result


def _task_id(month: str, row: dict[str, Any]) -> str:
    number = int(row.get("no") or 0)
    if number < 1:
        raise ValueError(f"invalid item number in {month}: {number}")
    return f"{month}-{number:04d}"


def _split_rank(*, split_seed: int, task_id: str) -> tuple[str, str]:
    digest = hashlib.sha256(f"{split_seed}:{task_id}".encode("utf-8")).hexdigest()
    return digest, task_id


def _theorem_types(value: object) -> list[str]:
    if isinstance(value, list):
        result = [str(item).strip() for item in value if str(item).strip()]
    else:
        text = str(value or "").strip()
        result = [text] if text else []
    return result or ["unknown"]


def _materialized_item(
    *,
    month: str,
    row: dict[str, Any],
    option_shuffle_seed: int,
) -> dict[str, Any]:
    task_id = _task_id(month, row)
    mcq = row.get("mcq")
    if not isinstance(mcq, dict):
        raise ValueError(f"{task_id} has no mcq object")
    question = str(mcq.get("question") or "").strip()
    correct = mcq.get("correct_choice")
    distractors = mcq.get("choices")
    if (
        not question
        or not isinstance(correct, dict)
        or not isinstance(distractors, list)
        or len(distractors) != 4
    ):
        raise ValueError(f"incomplete MCQ: {task_id}")
    source_choices = [correct, *distractors]
    normalized = [
        {
            "source_label": str(choice.get("label") or "").strip(),
            "text": str(choice.get("text") or "").strip(),
            "correct": index == 0,
        }
        for index, choice in enumerate(source_choices)
        if isinstance(choice, dict)
    ]
    if len(normalized) != 5 or any(not choice["text"] for choice in normalized):
        raise ValueError(f"invalid choices: {task_id}")
    random.Random(f"{option_shuffle_seed}:{task_id}").shuffle(normalized)
    choices = []
    answer = None
    for label, choice in zip("ABCDE", normalized, strict=True):
        choices.append({"label": label, "text": choice["text"]})
        if choice["correct"]:
            answer = label
    if answer is None:
        raise RuntimeError(f"lost correct choice while shuffling {task_id}")
    correct_text = str(correct.get("text") or "")
    return {
        "id": task_id,
        "month": month,
        "no": int(row["no"]),
        "paper_link": str(row.get("paper_link") or ""),
        "question": question,
        "choices": choices,
        "answer": answer,
        "theorem_type": _theorem_types(row.get("theorem_type")),
        "substitution_resistant": correct_text.startswith(
            "One of the remaining options is correct"
        ),
        "source_file": f"items/{task_id}.json",
    }


def materialize(
    *,
    source_root: str | Path,
    split_manifest_root: str | Path,
    output_root: str | Path,
    source_revision: str = SOURCE_REVISION,
) -> dict[str, Any]:
    if source_revision != SOURCE_REVISION:
        raise ValueError("LiveMathematicianBench source revision mismatch")
    source = Path(source_root).expanduser().resolve()
    split_root = Path(split_manifest_root).expanduser().resolve()
    output = Path(output_root).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    manifest = _load_manifest(split_root)
    rows_by_month = _load_sources(source)
    expected_source_counts = dict(manifest.get("source_counts") or {})
    observed_source_counts = {month: len(rows) for month, rows in rows_by_month.items()}
    if observed_source_counts != expected_source_counts:
        raise ValueError(
            "LiveMathematicianBench source counts changed: "
            f"{observed_source_counts} != {expected_source_counts}"
        )
    option_shuffle_seed = int(manifest["option_shuffle_seed"])
    items_by_id = {
        _task_id(month, row): _materialized_item(
            month=month,
            row=row,
            option_shuffle_seed=option_shuffle_seed,
        )
        for month, rows in rows_by_month.items()
        for row in rows
    }
    if len(items_by_id) != sum(observed_source_counts.values()):
        raise ValueError("LiveMathematicianBench contains duplicate task IDs")
    split_seed = int(manifest["split_seed"])
    month_split_counts = manifest.get("month_split_counts")
    if not isinstance(month_split_counts, dict):
        raise ValueError("manifest lacks month_split_counts")
    split_ids = {
        "train": [],
        "selection": [],
        "test": [],
    }
    for month in SOURCE_FILES:
        allocation = month_split_counts.get(month)
        if not isinstance(allocation, dict):
            raise ValueError(f"manifest lacks split allocation for {month}")
        counts = {split: int(allocation.get(split, -1)) for split in split_ids}
        if any(count < 0 for count in counts.values()):
            raise ValueError(f"invalid split allocation for {month}: {counts}")
        month_ids = sorted(
            (task_id for task_id in items_by_id if task_id.startswith(f"{month}-")),
            key=lambda task_id: _split_rank(
                split_seed=split_seed,
                task_id=task_id,
            ),
        )
        if sum(counts.values()) != len(month_ids):
            raise ValueError(
                f"split allocation for {month} has "
                f"{sum(counts.values())} tasks, expected "
                f"{len(month_ids)}"
            )
        train_end = counts["train"]
        selection_end = train_end + counts["selection"]
        split_ids["train"].extend(month_ids[:train_end])
        split_ids["selection"].extend(month_ids[train_end:selection_end])
        split_ids["test"].extend(month_ids[selection_end:])
    assigned_ids = [task_id for task_ids in split_ids.values() for task_id in task_ids]
    if (
        len(assigned_ids) != len(items_by_id)
        or len(set(assigned_ids)) != len(items_by_id)
        or set(assigned_ids) != set(items_by_id)
    ):
        raise ValueError("LiveMathematicianBench split assignment is not a partition")
    splits = {
        split: [items_by_id[task_id] for task_id in sorted(task_ids)]
        for split, task_ids in split_ids.items()
    }
    observed_counts = {split: len(rows) for split, rows in splits.items()}
    expected_counts = dict(manifest.get("counts") or {})
    if observed_counts != expected_counts:
        raise ValueError(
            "LiveMathematicianBench split counts changed: "
            f"{observed_counts} != {expected_counts}"
        )
    staging = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    try:
        item_root = staging / "dataset" / "items"
        item_root.mkdir(parents=True)
        for month, rows in rows_by_month.items():
            for row in rows:
                task_id = _task_id(month, row)
                (item_root / f"{task_id}.json").write_text(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
        for split_name, rows in splits.items():
            destination = staging / "splits" / split_name
            destination.mkdir(parents=True)
            (destination / "items.json").write_text(
                json.dumps(
                    rows,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
        receipt = {
            "schema": "splice.materialized-benchmark.v1",
            "name": "livemathematicianbench",
            "variant": "v7-202603-through-202606-hard",
            "version": SOURCE_REVISION,
            "source_repository": SOURCE_REPOSITORY,
            "source_files": SOURCE_FILES,
            "source_sha256": SOURCE_SHA256,
            "protocol": {
                "mode": "selection_without_proof_sketch",
                "split_strategy": ("fixed seeded month-stratified 2:1:7 partition"),
                "split_seed": split_seed,
                "train": "20% of each monthly hard set, modulo rounding",
                "selection": ("10% of each monthly hard set, modulo rounding"),
                "test": "70% of each monthly hard set, modulo rounding",
                "option_shuffle_seed": option_shuffle_seed,
                "answer_format": "\\boxed{A-E}",
                "metric": "exact_match_accuracy",
            },
            "data_root": "dataset",
            "split_root": "splits",
            "split_counts": observed_counts,
            "task_count": sum(observed_counts.values()),
        }
        (staging / "benchmark.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return receipt
