"""Lossless, benchmark-independent references for repeated public evidence text."""

from collections import Counter
from dataclasses import replace

PARTS = "splice_text_parts"
LITERAL = "splice_literal_items"


def execution_event_view(row, *, index_events=False):
    """Keep task, interface and every event; omit expanded actor prompt copies."""
    return {
        **{
            key: value
            for key, value in row.items()
            if key not in {"target_system_prompt", "target_user_prompt"}
        },
        "trajectory": [
            {
                **{
                    key: value
                    for key, value in event.items()
                    if key not in {"target_system_prompt", "target_user_prompt"}
                },
                **({"splice_event_index": index} if index_events else {}),
            }
            for index, event in enumerate(row["trajectory"])
        ],
    }


def replay_event_view(pairs, *, index_events=False):
    """Present selected executions, with a baseline only when the protocol supplies it."""

    return [
        replace(
            pair,
            payload={
                **pair.payload,
                **(
                    {
                        "baseline": [
                            execution_event_view(row, index_events=index_events)
                            for row in pair.payload["baseline"]
                        ]
                    }
                    if "baseline" in pair.payload
                    else {}
                ),
                "branches": [
                    {
                        **branch,
                        "rollouts": [
                            execution_event_view(row, index_events=index_events)
                            for row in branch["rollouts"]
                        ],
                    }
                    for branch in pair.payload["branches"]
                ],
            },
        )
        for pair in pairs
    ]


def pack_text(value, *, minimum_chars=256):
    counts = Counter()
    whole_counts = Counter()

    def visit(item):
        if isinstance(item, str):
            whole_counts[item] += 1
            counts.update(
                line.rstrip("\r\n") for line in item.splitlines(keepends=True)
            )
        elif isinstance(item, list):
            for child in item:
                visit(child)
        elif isinstance(item, dict):
            for child in item.values():
                visit(child)

    visit(value)
    repeated = dict.fromkeys(
        text
        for counter in (whole_counts, counts)
        for text, count in counter.items()
        if count > 1 and len(text) >= minimum_chars
    )
    # JSON persistence sorts dictionary keys. Reference identities must not depend
    # on whether an execution was freshly produced or loaded from its artifact.
    references = {text: f"text_{i + 1:04d}" for i, text in enumerate(sorted(repeated))}
    used = set()

    def reference(text):
        used.add(references[text])
        return {"ref": references[text]}

    def encode(item):
        if isinstance(item, str):
            if item in references:
                return {PARTS: [reference(item)]}
            parts = []
            found = False

            def literal(text):
                if text:
                    if parts and isinstance(parts[-1], str):
                        parts[-1] += text
                    else:
                        parts.append(text)

            for line in item.splitlines(keepends=True):
                body = line.rstrip("\r\n")
                if body in references:
                    found = True
                    parts.append(reference(body))
                    literal(line[len(body) :])
                else:
                    literal(line)
            return {PARTS: parts} if found else item
        if isinstance(item, list):
            return [encode(child) for child in item]
        if isinstance(item, dict):
            if PARTS in item or LITERAL in item:
                return {
                    LITERAL: [
                        [key, encode(child)] for key, child in sorted(item.items())
                    ]
                }
            return {key: encode(child) for key, child in item.items()}
        return item

    encoded = encode(value)
    return encoded, {ref: text for text, ref in references.items() if ref in used}


def unpack_text(value, shared):
    if isinstance(value, list):
        return [unpack_text(item, shared) for item in value]
    if isinstance(value, dict):
        if LITERAL in value:
            return {key: unpack_text(item, shared) for key, item in value[LITERAL]}
        if PARTS in value:
            return "".join(
                part if isinstance(part, str) else shared[part["ref"]]
                for part in value[PARTS]
            )
        return {key: unpack_text(item, shared) for key, item in value.items()}
    return value


EVIDENCE_ENCODING = """\nEvidence presentation
Repeated text is stored once in payload.shared_evidence_texts. A splice_text_parts
object denotes one original string: concatenate its literal strings and referenced
text in order, without inserting characters. References preserve the full evidence;
they are not summaries. A splice_literal_items object escapes an original dictionary.
"""
