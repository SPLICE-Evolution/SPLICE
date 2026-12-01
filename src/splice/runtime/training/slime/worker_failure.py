"""Publish the first command failure before distributed cleanup can block."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback
from contextlib import contextmanager
from pathlib import Path


def report_failure(request_path, error):
    """Keep the original error; reporting must never replace or delay it."""
    trace = "".join(traceback.format_exception(error))
    print(trace, file=sys.stderr, flush=True)
    temporary = None
    try:
        path = Path(request_path)
        if path.with_name("receipt.json").exists():
            return
        failure = {
            "error_type": type(error).__name__,
            "message": str(error),
            "traceback": trace,
            "pid": os.getpid(),
        }
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, prefix=".failure-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(failure, stream)
        # Publish atomically without overwriting an earlier rank's primary error.
        try:
            os.link(temporary, path.with_name("failure.json"))
        except FileExistsError:
            pass
    except Exception as reporting_error:
        print(
            f"Could not record worker failure: {reporting_error}",
            file=sys.stderr,
            flush=True,
        )
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def command_failure(request_path):
    try:
        yield
    except BaseException as error:
        report_failure(request_path, error)
        raise


def report_active_failure(error):
    """A rank reports against the coordinator's currently outstanding command."""
    try:
        control = Path(os.environ["SPLICE_TRAIN_REQUEST"])
        active = json.loads(control.with_name("active_command.json").read_text())
        report_failure(active["request_path"], error)
    except Exception as reporting_error:
        print(
            f"Could not locate active worker command: {reporting_error}",
            file=sys.stderr,
            flush=True,
        )
