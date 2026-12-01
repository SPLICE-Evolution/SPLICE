"""Small command surface for knowledge evolution, training, and evaluation."""

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="splice", description="SPLICE knowledge evolution and policy training"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("evolve", "train"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True, type=Path)
        command.add_argument("--run-dir", type=Path)
        command.add_argument(
            "--dry-run",
            action="store_true",
            help="show resolved settings without model requests",
        )
    resume = commands.add_parser("resume", help="continue the last complete boundary")
    resume.add_argument("--run-dir", required=True, type=Path)
    evaluate = commands.add_parser(
        "evaluate", help="evaluate the final saved knowledge and policy"
    )
    evaluate.add_argument("--run-dir", required=True, type=Path)
    evaluate.add_argument("--split", choices=("selection", "test"), default="test")
    evaluate.add_argument(
        "--size", type=int, default=0, help="0 means the entire split"
    )
    evaluate.add_argument("--seed", type=int, default=44)
    evaluate.add_argument("--replicates", type=int, default=1)
    evaluate.add_argument("--output-dir", type=Path)
    prepare = commands.add_parser(
        "prepare", help="materialize downloaded benchmark inputs"
    )
    prepare.add_argument(
        "--benchmark",
        required=True,
        choices=(
            "livemathematicianbench",
            "livecodebench",
            "spreadsheetbench",
            "webshop",
        ),
    )
    prepare.add_argument("--source-root", type=Path)
    prepare.add_argument("--source-archive", type=Path)
    prepare.add_argument("--split-manifest-root", type=Path)
    prepare.add_argument("--output-root", required=True, type=Path)
    commands.add_parser("list", help="list the included benchmarks and execution modes")
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            print(
                json.dumps(
                    {
                        "benchmarks": [
                            "livemathematicianbench",
                            "livecodebench",
                            "spreadsheetbench",
                            "webshop",
                        ],
                        "modes": ["evolve", "sync", "async"],
                    },
                    indent=2,
                )
            )
            return 0
        if args.command == "prepare":
            from .materialize import prepare

            return prepare(args)
        from .run import evaluate, resume, run

        return {"evolve": run, "train": run, "resume": resume, "evaluate": evaluate}[
            args.command
        ](args)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        print(f"splice: {exc}", file=sys.stderr)
        return 1
