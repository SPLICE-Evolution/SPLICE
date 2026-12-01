"""Atomic run-local records and complete-boundary markers."""

import json
import os
import tempfile
from pathlib import Path

from ..core.serialization import to_primitive


class ArtifactStore:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, relative_path: str) -> Path:
        path = (self.root / relative_path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"artifact path escapes run directory: {relative_path}")
        return path

    def write_text(self, relative_path: str, content: str) -> str:
        path = self.path(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return relative_path

    def write_json(self, relative_path: str, value) -> str:
        return self.write_text(
            relative_path,
            json.dumps(to_primitive(value), ensure_ascii=False, indent=2) + "\n",
        )

    def ensure_json(self, relative_path: str, value) -> str:
        """Keep an existing boundary record; create it on its first commit."""
        if not self.exists(relative_path):
            self.write_json(relative_path, value)
        return relative_path

    def read_json(self, relative_path: str):
        return json.loads(self.path(relative_path).read_text(encoding="utf-8"))

    def exists(self, relative_path: str) -> bool:
        return self.path(relative_path).exists()
