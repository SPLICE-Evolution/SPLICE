"""Isolated bridge to the pinned official LiveCodeBench evaluator."""

from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any


def _load_run_test(evaluator: Path):
    evaluator = evaluator.resolve()
    if not evaluator.is_file():
        raise FileNotFoundError(
            f"official LiveCodeBench evaluator is missing: {evaluator}"
        )
    spec = importlib.util.spec_from_file_location(
        "_splice_livecodebench_testing_util",
        evaluator,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load evaluator: {evaluator}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_test


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _json_value(value.item())
        except (TypeError, ValueError):
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def evaluate(payload: dict[str, Any], *, evaluator_file: Path) -> dict:
    sample = payload.get("sample")
    code = payload.get("code")
    timeout = int(payload.get("timeout_seconds") or 6)
    if not isinstance(sample, dict) or not isinstance(code, str):
        raise ValueError("worker payload requires sample and code")
    run_test = _load_run_test(evaluator_file)
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                results, metadata = run_test(
                    sample,
                    test=code,
                    debug=False,
                    timeout=timeout,
                )
            except SystemExit as exc:
                # Candidate programs can call exit()/sys.exit() at import time.
                # The pinned evaluator lets that BaseException escape instead of
                # returning its normal runtime-error sentinel. Treat it like an
                # ordinary failed submission so one bad program does not make an
                # otherwise complete benchmark batch invalid.
                results = [-2]
                metadata = {
                    "error_code": -2,
                    "error_message": f"SystemExit: {exc.code}",
                }
        log.seek(0)
        evaluator_log = log.read()[-4_000:]
    metadata = metadata if isinstance(metadata, dict) else {}
    return {
        "results": _json_value(results),
        "metadata": {
            key: _json_value(metadata[key])
            for key in (
                "error_code",
                "error_message",
                "execution time",
            )
            if key in metadata
        },
        "evaluator_log": evaluator_log,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluator-file", type=Path, required=True)
    parser.add_argument("--payload-file", type=Path, required=True)
    parser.add_argument("--result-file", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        payload = json.loads(args.payload_file.read_text(encoding="utf-8"))
        result = evaluate(
            payload,
            evaluator_file=args.evaluator_file,
        )
    except BaseException as exc:
        result = {
            "worker_error": f"{type(exc).__name__}: {exc}",
        }
    # Generated programs can leave threads writing to stdout after run_test returns.
    args.result_file.write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0 if "worker_error" not in result else 1


if __name__ == "__main__":
    raise SystemExit(main())
