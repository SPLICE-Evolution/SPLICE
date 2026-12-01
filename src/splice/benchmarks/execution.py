"""Bounded, network-disabled containers for benchmark-generated programs.

A local Docker or Podman engine and a prebuilt image are required. There is no
host-Python fallback. Only explicitly named input files and an empty output
directory enter the container; model credentials and host environment do not.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence


class ContainerExecutionError(RuntimeError):
    """Infrastructure failure, not a failed benchmark solution."""


@dataclass(frozen=True)
class ContainerConfig:
    runtime: str = "docker"
    image: str = "splice-execution:local"
    memory_mb: int = 2048
    cpus: float = 1.0
    pids_limit: int = 128

    def __post_init__(self) -> None:
        if self.runtime not in {"docker", "podman"}:
            raise ValueError("execution runtime must be docker or podman")
        if (
            not self.image
            or self.image.startswith("-")
            or any(c.isspace() for c in self.image)
        ):
            raise ValueError("execution image must be a nonempty image reference")
        if self.memory_mb < 128 or not 0 < self.cpus <= 64 or self.pids_limit < 8:
            raise ValueError("invalid container resource limits")


def _mount(source: Path, target: str, *, readonly: bool) -> list[str]:
    source = source.resolve(strict=True)
    path = PurePosixPath(target)
    if (
        not path.is_absolute()
        or ".." in path.parts
        or "," in target
        or "," in str(source)
    ):
        raise ValueError("unsafe container mount path")
    spec = f"type=bind,source={source},target={target}"
    return ["--mount", spec + (",readonly" if readonly else "")]


def run_container(
    *,
    config: ContainerConfig,
    command: Sequence[str],
    inputs: Mapping[str, Path],
    output_dir: Path,
    output_files: Sequence[str],
    timeout_seconds: int,
    environment: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run with bounded output capture and destroy the container before returning."""
    if timeout_seconds < 1:
        raise ValueError("execution timeout must be positive")
    runtime = shutil.which(config.runtime, path="/usr/local/bin:/usr/bin:/bin")
    if runtime is None:
        raise ContainerExecutionError(
            f"{config.runtime} is required for code execution"
        )
    if not output_dir.is_dir() or any(output_dir.iterdir()):
        raise ValueError("container output directory must exist and be empty")
    name = f"splice-execution-{uuid.uuid4().hex}"
    # The client also receives no caller credentials, config, proxy or remote
    # daemon variables. Rootless runtime sockets need explicit engine setup.
    client_env = {"PATH": "/usr/local/bin:/usr/bin:/bin"}
    uid, gid = os.getuid(), os.getgid()
    args = [
        runtime,
        "run",
        "--rm",
        "--name",
        name,
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user",
        f"{uid or 65534}:{gid or 65534}",
        "--memory",
        f"{config.memory_mb}m",
        "--memory-swap",
        f"{config.memory_mb}m",
        "--cpus",
        str(config.cpus),
        "--pids-limit",
        str(config.pids_limit),
        "--ulimit",
        "nofile=256:256",
        "--ulimit",
        "fsize=67108864:67108864",
        "--log-driver=none",
        "--init",
        "--workdir=/tmp",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,noexec,size=64m,mode=1777",
    ]
    for target, source in inputs.items():
        if not source.is_file() or not target.startswith("/input/"):
            raise ValueError("container inputs must be files under /input")
        args.extend(_mount(source, target, readonly=True))
    for filename in output_files:
        if not filename or Path(filename).name != filename or filename in {".", ".."}:
            raise ValueError("output filenames must be plain basenames")
        output_path = output_dir / filename
        output_path.touch(mode=0o600, exist_ok=False)
        if uid == 0:
            os.chown(output_path, 65534, gid or 65534)
        args.extend(_mount(output_path, f"/output/{filename}", readonly=False))
    args.extend(["--entrypoint=/usr/bin/env", config.image, "-i"])
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        "LANG": "C.UTF-8",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        **(environment or {}),
    }
    for key, value in env.items():
        if not key.replace("_", "").isalnum() or "=" in key or "\x00" in value:
            raise ValueError("invalid container environment entry")
        args.append(f"{key}={value}")
    args.extend(command)
    output = bytearray()
    process = subprocess.Popen(
        args,
        env=client_env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    def drain() -> None:
        assert process.stdout is not None
        while chunk := process.stdout.read(8192):
            output.extend(chunk)
            if len(output) > 24_000:
                del output[:-24_000]

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    timed_out = False
    try:
        try:
            process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
    finally:
        # Killing only the CLI would leave the generated program running.
        try:
            cleanup = subprocess.run(
                [runtime, "rm", "--force", name],
                env=client_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=15,
                check=False,
                text=True,
            )
            if cleanup.returncode and not any(
                marker in cleanup.stdout.lower()
                for marker in (
                    "no such container",
                    "no container with",
                    "does not exist",
                )
            ):
                raise ContainerExecutionError(
                    f"container cleanup failed: {name}: {cleanup.stdout[-1000:]}"
                )
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            reader.join(timeout=5)
            if process.stdout is not None:
                process.stdout.close()
    captured = output.decode("utf-8", errors="replace")
    if timed_out:
        return subprocess.CompletedProcess(
            args, 124, f"execution timed out after {timeout_seconds}s\n{captured}"
        )
    if process.returncode in {125, 126, 127}:
        raise ContainerExecutionError(f"container runtime failed: {captured[-2000:]}")
    return subprocess.CompletedProcess(args, process.returncode, captured)


def require_output_file(path: Path, *, max_bytes: int = 64 * 1024 * 1024) -> None:
    """Reject links, devices and oversized artifacts before reading on the host."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("container did not produce a regular output file")
    if path.stat().st_size > max_bytes:
        raise ValueError("container output exceeds the artifact size limit")
