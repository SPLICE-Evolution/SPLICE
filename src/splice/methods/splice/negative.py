"""Summarize changed guidance supported by common-regression replay evidence."""

from .contracts import (
    checked,
    negative_change_sources,
    negative_quote_evidence_check,
    worst_common_gain_negative_check,
)
from .document import truncate_knowledge

WORST_EDIT_NEGATIVE = """Summarize only the behavioral CHANGES in the supplied documents.

## Your Task

The two source evolution rounds did not produce a new accepted knowledge
update. For each round, any supplied task has the highest positive common
gain on negated utility gains, with a strict majority of evolution views
degrading.

## Inputs

- Changed knowledge candidates.
- Their exact diffs against the unchanged current knowledge (the supplied
  original).
- Baseline and degrading replay evidence.

## Requirements

- Compare each modified document against the current knowledge by
  MEANING, not just line diff. Rewriting or shortening an existing rule
  is not a new rule.
- Before including each summary, ask whether an agent already following
  the entire current knowledge would make a different decision because
  of this instruction. If not, omit it.
- For each distinct added or modified instruction, identify its source
  evolution view, cite its supplied change_id. Summarize only that
  behavioral difference in `summary`, using direct instructions that
  stand alone.
- Preserve the meaning of changed guidance, including mistakes. Do not
  correct it, negate it, or turn it into advice about avoiding mistakes.
- Do not copy unchanged content of the current knowledge or infer
  guidance from pure deletions.

## Output

The summaries will be joined directly into the noisy knowledge. Return JSON:

{
  "changes": [
    {"change_id": "...", "summary": "Standalone instruction describing only the change"}
  ]
}

Return {"changes": []} when there is no identifiable added or modified guidance.
"""


def replay_summary(evidence):
    """Keep task/actions/outcomes; repeated actor prompts obscure document changes."""

    def episode(row):
        return {
            k: row[k] for k in ("attempt_id", "public_task", "outcome") if k in row
        } | {
            "trajectory": [
                {
                    k: event[k]
                    for k in ("step", "action", "reward", "done", "parse_status")
                    if k in event
                }
                for event in row["trajectory"]
            ]
        }

    return {
        "baseline": [episode(row) for row in evidence["baseline"]],
        "branches": [
            {
                "branch_id": branch["branch_id"],
                "rollouts": [episode(row) for row in branch["rollouts"]],
            }
            for branch in evidence["branches"]
        ],
    }


def summarize_worst_edits(updater, *, original, rounds, root):
    updater.store.write_json(
        f"{root}/collection.json",
        {
            "source_mode": "common_regression",
            "gain_direction": -1,
            "source_round_ids": [row["round_id"] for row in rounds],
            "selected_task_count": sum(len(row["tasks"]) for row in rounds),
        },
    )
    if not any(row["tasks"] for row in rounds):
        result = {"content": ""}
        updater.store.write_json(
            f"{root}/skipped.json", {"reason": "no_common_regression_edits"}
        )
    else:
        summaries = [
            {
                **r,
                "tasks": [
                    {**t, "replay_evidence": replay_summary(t["replay_evidence"])}
                    for t in r["tasks"]
                ],
            }
            for r in rounds
        ]
        collected = updater.call(
            root + "/worst_common_gain_negative",
            system=WORST_EDIT_NEGATIVE,
            payload={"original": original, "rounds": summaries},
            validator=lambda value: checked(
                worst_common_gain_negative_check,
                value,
                original=original,
                rounds=rounds,
            ),
        )
        sources = negative_change_sources(rounds)
        expanded = {
            "changes": [
                {**sources[row["change_id"]], "summary": row["summary"]}
                for row in collected["changes"]
            ]
        }
        negative_quote_evidence_check(expanded, original=original, rounds=rounds)
        updater.store.write_json(f"{root}/source_id_summaries.json", collected)
        updater.store.write_json(f"{root}/changes.json", expanded)
        result = {
            "content": "\n\n".join(
                dict.fromkeys(row["summary"].strip() for row in collected["changes"])
            )
        }
    result["content"] = truncate_knowledge(
        result["content"], updater.knowledge_max_chars
    )
    updater.store.write_json(f"{root}/result.json", result)
    if result["content"]:
        updater.store.write_text(f"{root}/NEGATIVE_SKILL.md", result["content"])
    return result
