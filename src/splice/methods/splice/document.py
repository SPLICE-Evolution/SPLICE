"""The single complete SKILL.md used by SPLICE."""

import difflib

from ...core.models import SkillState

REPRESENTATION = "splice.skilldoc.v3"


def truncate_knowledge(content, max_chars=6000):
    """Keep a deterministic prefix, counting Unicode characters rather than bytes."""
    if not isinstance(content, str):
        raise ValueError("Knowledge must be text")
    if type(max_chars) is not int or max_chars <= 0:
        raise ValueError("Knowledge character limit must be a positive integer")
    return content[:max_chars]


def files_from_skill(skill: SkillState) -> dict[str, str]:
    if skill.metadata["representation"] != REPRESENTATION:
        raise ValueError("SPLICE requires the current single-document state schema")
    if len(skill.entries) != 1 or skill.entries[0]["path"] != "SKILL.md":
        raise ValueError("SPLICE state must contain exactly SKILL.md")
    content = skill.entries[0]["content"]
    if not isinstance(content, str) or content != skill.content:
        raise ValueError("SPLICE document state is inconsistent")
    return {"SKILL.md": content}


def validate_files(files, *, max_chars=None):
    if set(files) != {"SKILL.md"} or not isinstance(files["SKILL.md"], str):
        raise ValueError("SPLICE requires exactly one Markdown document")
    if max_chars is not None and len(files["SKILL.md"]) > max_chars:
        raise ValueError(
            f"Document has {len(files['SKILL.md'])} characters; maximum {max_chars}"
        )


def changes_between(parent, candidate):
    return [
        {"path": path, "content": candidate.get(path)}
        for path in sorted(parent.keys() | candidate.keys())
        if parent.get(path) != candidate.get(path)
    ]


def unified_diff(parent, candidate):
    return "".join(
        "".join(
            difflib.unified_diff(
                parent.get(path, "").splitlines(keepends=True),
                candidate.get(path, "").splitlines(keepends=True),
                fromfile=f"best/{path}",
                tofile=f"candidate/{path}",
            )
        )
        for path in sorted(parent.keys() | candidate.keys())
        if parent.get(path) != candidate.get(path)
    )
