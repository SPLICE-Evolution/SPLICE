"""Shorten only explicitly historical evidence after a context rejection.

Current tasks, knowledge, references and tool structures stay intact. Original
complete evidence remains in method artifacts; this is only an input view.
"""

import json
import math
import re
from copy import deepcopy

from ..errors import InferenceContextLengthError

_HISTORY = {
    "trajectory",
    "formatted_trajectory",
    "formatted_trajectory_parts",
    "trace_summary",
    "execution_events",
    "history",
    "previous_steps_in_epoch",
    "previous_attempts_feedback",
    "feedback_history",
    "previous_response",
}
_PROTECTED = {
    "task",
    "public_task",
    "task_description",
    "task_constraints",
    "current_task",
    "current_skill",
    "current_knowledge",
    "original_best",
    "source_knowledge",
    "skill",
    "knowledge",
    "proposal",
    "target_system_prompt",
    "target_user_prompt",
    "system",
    "task_id",
    "attempt_id",
    "id",
    "role",
    "type",
    "action",
    "code",
    "arguments",
    "training_reference",
    "final_observable_action",
    "name",
    "ref",
    "adapter",
    "shared_target_system_prompts",
    "shared_target_user_prompts",
    "splice_literal_items",
}
_HISTORICAL_ACTOR_PROMPTS = {
    "target_user_prompt",
    "target_user_prompt_parts",
    "shared_target_user_prompts",
}
_NOTICE = (
    "Input window notice: marked historical evidence has been shortened. "
    "Do not infer omitted content. Complete original evidence is retained in artifacts."
)


def _bytes(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def context_overflow(error):
    text = str(error)
    patterns = (
        r"maximum context length of\s+(\d+)\s+tokens.*?(\d+)\s+tokens from the input messages",
        r"maximum context length is\s*([\d,]+)\s*tokens.*?prompt contains (?:at least )?([\d,]+)\s*input tokens",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.I | re.S)
        if match:
            return {
                "window_tokens": int(match[1].replace(",", "")),
                "input_tokens": int(match[2].replace(",", "")),
            }
    match = re.search(
        r"(?:input|prompt).*?([\d,]+)\s*tokens.*?(?:context length|maximum).*?([\d,]+)",
        text,
        re.I,
    )
    if match:
        return {
            "input_tokens": int(match[1].replace(",", "")),
            "window_tokens": int(match[2].replace(",", "")),
        }
    if re.search(
        r"context_length_exceeded|(?:prompt|input) (?:is )?too long|maximum context length|context (?:length|window).*exceed",
        text,
        re.I,
    ):
        return {"input_tokens": None, "window_tokens": None}
    return None


def _history_slots(root):
    """Only trim explicit history; shared text referenced by protected fields stays."""
    slots, history_refs, protected_refs, tables = [], set(), set(), []

    def walk(value, path=(), history=False, protected=False, evidence=False):
        if isinstance(value, dict):
            if isinstance(value.get("ref"), str):
                (history_refs if history and not protected else protected_refs).add(
                    value["ref"]
                )
            for key, child in value.items():
                if key == "shared_evidence_texts" and isinstance(child, dict):
                    tables.append((child, path + (key,)))
                    continue
                # Within method evidence these are old actor inputs, often
                # expanded observations/history, not this optimizer's task/K.
                actor_history = evidence and key in _HISTORICAL_ACTOR_PROMPTS
                walk(
                    child,
                    path + (key,),
                    history or key in _HISTORY or actor_history,
                    protected or (key in _PROTECTED and not actor_history),
                    evidence or key == "method_evidence",
                )
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, path + (index,), history, protected, evidence)
        elif isinstance(value, str) and history and not protected and len(value) > 256:
            slots.append((path, value))

    walk(root)
    for table, path in tables:
        for key in sorted(history_refs - protected_refs):
            value = table.get(key)
            if isinstance(value, str) and len(value) > 256:
                slots.append((path + (key,), value))
    return slots


def _set(root, path, value):
    for component in path[:-1]:
        root = root[component]
    root[path[-1]] = value


def _encoded_leaf_size(value, serialized):
    # JSON evidence inside a chat message is escaped again by the request.
    # Account for that encoding when measuring the reduction.
    encoded = _bytes(value)
    return len(_bytes(encoded.decode("utf-8"))) if serialized else len(encoded)


def _shorten(value, bytes_to_remove, *, serialized):
    """Keep both ends; account for JSON escaping, report character positions."""
    original_size = _encoded_leaf_size(value, serialized)

    def candidate(keep):
        left, right = (keep + 1) // 2, keep // 2
        marker = (
            f"\n[... {len(value) - keep} characters removed for input window ...]\n"
        )
        return (
            value[:left] + marker + (value[-right:] if right else ""),
            left,
            len(value) - right,
        )

    low, high, chosen = 128, len(value) - 1, None
    while low <= high:
        keep = (low + high) // 2
        result = candidate(keep)
        if original_size - _encoded_leaf_size(result[0], serialized) >= bytes_to_remove:
            chosen, low = result, keep + 1
        else:
            high = keep - 1
    return chosen or candidate(128)


def truncate_history(request, bytes_to_remove):
    result = deepcopy(request)
    roots = []
    for index, message in enumerate(result["messages"]):
        content = message.get("content")
        if not isinstance(content, str):
            continue
        try:
            parsed = json.loads(content)
        except ValueError:
            continue
        if isinstance(parsed, (dict, list)):
            roots.append((index, parsed))
    slots = [
        (len(text.encode("utf-8")), index, path, text)
        for index, (_, root) in enumerate(roots)
        for path, text in _history_slots(root)
    ]
    edits, changed, remaining = [], set(), bytes_to_remove
    for _, index, path, value in sorted(
        slots, key=lambda row: (-row[0], row[1], str(row[2]))
    ):
        if remaining <= 0:
            break
        shortened, begin, end = _shorten(value, remaining, serialized=True)
        removed = _encoded_leaf_size(value, True) - _encoded_leaf_size(shortened, True)
        if removed <= 0:
            continue
        _set(roots[index][1], path, shortened)
        changed.add(index)
        remaining -= removed
        edits.append(
            {
                "message_index": roots[index][0],
                "json_path": list(path),
                "removed_char_start": begin,
                "removed_char_end": end,
            }
        )
    for index in changed:
        message_index, parsed = roots[index]
        result["messages"][message_index]["content"] = _bytes(parsed).decode("utf-8")
    if edits and not any(
        message.get("content") == _NOTICE for message in result["messages"]
    ):
        result["messages"].insert(0, {"role": "system", "content": _NOTICE})
    return result, edits


def fit_rejected_request(request, error, *, context_window, output_tokens):
    overflow = context_overflow(error)
    if overflow is None:
        return None
    reported = overflow["window_tokens"]
    window = (
        min(context_window, reported)
        if context_window and reported
        else context_window or reported
    )
    if window is None:
        raise InferenceContextLengthError(
            "Context rejected without a known window; set context_window explicitly"
        ) from error
    available = window - output_tokens - 1
    if available <= 0:
        raise InferenceContextLengthError(
            "Output reservation exhausts the context window"
        ) from error
    inputs = overflow["input_tokens"]
    fraction = max(0.2, 1 - available / inputs) if inputs else 0.2
    size = len(_bytes(request))
    fitted, edits = truncate_history(
        request, math.ceil(size * fraction) + len(_NOTICE) + 64
    )
    if not edits or len(_bytes(fitted)) >= size:
        raise InferenceContextLengthError(
            "Context exceeds the limit and no more eligible history can be shortened; "
            "task, knowledge, tools and output reservation were preserved"
        ) from error
    return fitted, edits
