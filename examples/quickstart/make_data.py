"""Create a tiny, synthetic multiple-choice dataset without model or data downloads."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def make_data(output_root: Path) -> dict[str, int]:
    """Use the real math adapter's schema, with disjoint questions in every split."""
    output_root.mkdir(parents=True, exist_ok=False)
    counts = {"train": 6, "selection": 3, "test": 3}
    for split_index, (split, count) in enumerate(counts.items()):
        rows = []
        for index in range(count):
            left = 2 + 10 * split_index + index
            right = 3 + index
            answer = left + right
            choices = [answer - 2, answer - 1, answer, answer + 1, answer + 2]
            random.Random(f"synthetic-addition:{split}:{index}").shuffle(choices)
            rows.append(
                {
                    "id": f"synthetic-{split}-{index + 1:02d}",
                    "question": f"What is {left} + {right}?",
                    "choices": [
                        {"label": label, "text": str(value)}
                        for label, value in zip("ABCDE", choices, strict=True)
                    ],
                    "answer": "ABCDE"[choices.index(answer)],
                    "theorem_type": ["synthetic-arithmetic"],
                }
            )
        destination = output_root / "splits" / split
        destination.mkdir(parents=True)
        (destination / "items.json").write_text(
            json.dumps(rows, indent=2) + "\n",
            encoding="utf-8",
        )
    (output_root / "dataset").mkdir()
    (output_root / "README.txt").write_text(
        "Synthetic arithmetic for exercising SPLICE's math task interface.\n"
        "These are not LiveMathematicianBench questions or benchmark results.\n"
        "TRAIN, selection and test use independent question IDs and operands.\n",
        encoding="utf-8",
    )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("data/quickstart"))
    args = parser.parse_args()
    print(json.dumps(make_data(args.output_root), sort_keys=True))


if __name__ == "__main__":
    main()
