"""Current output contracts, validated once at the model boundary."""

import json
import re

from jsonschema import Draft202012Validator


class OutputContractError(ValueError):
    pass


def obj(**properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


TEXT = {"type": "string"}
IDS = {"type": "array", "items": TEXT}
SCHEMAS = {
    "prompt_revision": obj(
        prompts={
            "type": "array",
            "items": obj(branch_id=TEXT, strategy=TEXT, rationale=TEXT),
        }
    ),
    "doc_propose": obj(proposal=TEXT, sources=IDS, rationale=TEXT),
    "doc_edit": obj(content=TEXT, rationale=TEXT),
    "consolidation_propose": obj(proposal=TEXT, rationale=TEXT),
    "worst_common_gain_negative": obj(
        changes={"type": "array", "items": obj(change_id=TEXT, summary=TEXT)},
    ),
    "recent_rejected_negative": obj(
        changes={"type": "array", "items": obj(change_id=TEXT, summary=TEXT)},
    ),
    "negative_quote_evidence": obj(
        changes={
            "type": "array",
            "items": obj(
                round_id=TEXT,
                task_id=TEXT,
                branch_id=TEXT,
                before_quote=TEXT,
                after_quote=TEXT,
                summary=TEXT,
            ),
        }
    ),
}


def require(condition, message):
    if not condition:
        raise OutputContractError(message)


def meaningful(value):
    return isinstance(value, str) and bool(value.strip())


def checked(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except OutputContractError as exc:
        return [str(exc)]
    return []


def structure(value, stage):
    errors = list(Draft202012Validator(SCHEMAS[stage]).iter_errors(value))
    require(not errors, "; ".join(e.message for e in errors)[:2000])


def prompt_check(value, branch_ids, *, max_strategy_chars=None):
    structure(value, "prompt_revision")
    rows = value["prompts"]
    require(
        [r["branch_id"] for r in rows] == branch_ids,
        "preserve every requested branch ID and order",
    )
    require(
        all(meaningful(r["strategy"]) and meaningful(r["rationale"]) for r in rows),
        "provide complete strategies and rationales",
    )
    if max_strategy_chars is not None:
        require(
            all(len(r["strategy"]) <= max_strategy_chars for r in rows),
            f"provide strategies <= {max_strategy_chars} chars",
        )
    require(
        len({r["strategy"].strip() for r in rows}) == len(rows),
        "do not return identical strategies",
    )


def normalize_proposal_sources(value, sources):
    """Resolve only exact IDs or unambiguous task aliases in this supplied view."""
    structure(value, "doc_propose")
    allowed = set(sources)
    aliases = {}
    for source in allowed:
        match = re.search(r"/train/([^/]+)/rep[0-9]+$", source)
        if match:
            aliases.setdefault(match[1], set()).add(source)
    normalized, mappings = [], []
    for index, source in enumerate(value["sources"]):
        canonical = source
        if source not in allowed:
            candidates = aliases.get(source.removeprefix("attempt_id:"), set())
            if len(candidates) == 1:
                canonical = next(iter(candidates))
                mappings.append(
                    {"index": index, "original": source, "canonical": canonical}
                )
        normalized.append(canonical)
    return {**value, "sources": normalized}, mappings


def proposal_check(value, sources):
    structure(value, "doc_propose")
    require(meaningful(value["rationale"]), "provide a rationale")
    allowed = list(dict.fromkeys(sources))
    invalid = [source for source in value["sources"] if source not in set(allowed)]
    require(
        not invalid,
        "cite only supplied attempt IDs: "
        + json.dumps(
            {"invalid_sources": invalid, "allowed_attempt_ids": allowed},
            ensure_ascii=False,
        ),
    )
    require(
        bool(value["proposal"].strip()) == bool(value["sources"]),
        "a proposal requires sources; an empty proposal has no sources",
    )


def document_check(value, *, max_chars=None, allow_empty=False):
    structure(value, "doc_edit")
    require(meaningful(value["rationale"]), "provide an editor rationale")
    require(
        (allow_empty and value["content"] == "") or meaningful(value["content"]),
        "write a complete document",
    )
    characters = len(value["content"])
    if max_chars is not None and characters > max_chars:
        raise OutputContractError(
            f"document exceeds character budget {max_chars}: found {characters} "
            f"characters including whitespace; remove at least {characters - max_chars} "
            "characters while retaining a complete document"
        )


def consolidation_check(value):
    structure(value, "consolidation_propose")
    require(meaningful(value["rationale"]), "provide a consolidation rationale")


def worst_common_gain_negative_check(value, *, original, rounds):
    structure(value, "worst_common_gain_negative")
    sources = negative_change_sources(rounds)
    for change in value["changes"]:
        require(change["change_id"] in sources, "cite a supplied change_id")
        require(meaningful(change["summary"]), "summarize the cited change")


def negative_change_sources(rounds):
    return {
        change["change_id"]: {
            "round_id": r["round_id"],
            "task_id": t["task_id"],
            "branch_id": m["branch_id"],
            "before_quote": change["before_quote"],
            "after_quote": change["after_quote"],
        }
        for r in rounds
        for t in r["tasks"]
        for m in t["modifications"]
        for change in m["changes"]
    }


def recent_rejected_negative_check(value, *, sources):
    structure(value, "recent_rejected_negative")
    for row in value["changes"]:
        require(row["change_id"] in sources, "cite a supplied change_id")
        require(meaningful(row["summary"]), "summarize the cited change")


def negative_quote_evidence_check(value, *, original, rounds):
    structure(value, "negative_quote_evidence")
    sources = {
        (r["round_id"], t["task_id"], m["branch_id"]): m["modified"]
        for r in rounds
        for t in r["tasks"]
        for m in t["modifications"]
    }

    def normalize(text):
        return " ".join(text.casefold().split())

    for change in value["changes"]:
        key = tuple(change[k] for k in ("round_id", "task_id", "branch_id"))
        require(key in sources, "cite a supplied degrading branch and selected task")
        before, after = change["before_quote"], change["after_quote"]
        require(before == "" or before in original, "before_quote must quote best")
        require(
            meaningful(after) and after in sources[key],
            "after_quote must quote the cited modified document verbatim",
        )
        require(
            normalize(after) not in normalize(original),
            "after_quote must identify a change, not unchanged best content",
        )
        require(meaningful(change["summary"]), "summarize the cited change")
