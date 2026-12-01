"""Collect degrading branch edits supported by common TRAIN replay regressions."""

from ..core.models import Split
from ..core.serialization import episode_result_from_dict
from ..methods.splice.contracts import checked, recent_rejected_negative_check
from ..methods.splice.document import truncate_knowledge
from ..methods.splice.evidence import training_evidence
from ..methods.splice.negative import replay_summary
from .internalization import changed_spans
from .joint_selection import select_common_gain_tasks

RECENT_REJECTED_NEGATIVE = """Summarize only the behavioral CHANGES in the supplied documents.

## Your Task

Each source evolution round produced a consolidated candidate that was rejected.
The supplied rounds are the most recent at most two such rounds; they need not
be consecutive or share an editing parent. Each round supplies at most two TRAIN
tasks with the highest positive common gains on NEGATED replay deltas, with a
strict majority of branches degrading. A positive common_gain here measures
shared degradation, not improvement; task_delta retains its original sign.

## Inputs

- Each round's original: the actual knowledge used to edit its branches. This
  may differ from another round's original, the currently admitted knowledge,
  or the parent used for later consolidation.
- Modified branch documents and exact before/after spans with change_ids.
  Only degrading branches supply these changed instructions.
- Matched TRAIN baseline and replay evidence. Replay evidence retains every
  branch to explain the selection statistic.

## Requirements

- Compare each modified document against its own round's entire original by
  MEANING, not just line diff. Rewriting or shortening an existing rule is not
  a new rule. Do not substitute another round's or the current knowledge.
- Before including each summary, ask whether an agent already following that
  entire original would make a different decision because of this instruction.
  If not, omit it.
- For each distinct added or modified instruction, identify its source branch
  and cite one supplied change_id. Summarize only that behavioral difference
  in summary, using direct instructions that stand alone. One changed span may
  contain several distinct instructions; these may cite the same change_id.
- Preserve the meaning of changed guidance, including mistakes. Do not correct
  or negate it, or turn it into advice about avoiding mistakes.
- Do not copy inherited guidance, summarize wording-only changes, infer guidance
  from pure deletions, or return task solutions or the entire branch.
- Rejection does not prove that any particular instruction caused failure.
  Do not invent a causal explanation or derive new rules from a failed action.
- Consider the supplied tasks from every round, and deduplicate equivalent
  behaviors across tasks and rounds. Exact quotations are retained by the
  program; do not regenerate them. Do not edit or apply anything to an original.

## Output

The summaries will be joined directly into an independent noisy knowledge
document. Return JSON:

{
  "changes": [
    {"change_id": "...", "summary": "Standalone instruction describing only the change"}
  ]
}

Return {"changes": []} when there is no identifiable added or modified guidance.
"""


def remember_rejection(roots, root, status):
    """Accepted/failed/no-update rounds do not erase genuine recent rejections."""
    return list(dict.fromkeys([*roots, *([root] if status == "rejected" else [])]))[-2:]


def collect_recent_negative(protocol, *, roots, destination):
    """Take up to two tasks with positive common regression per recent rejection."""
    roots = list(dict.fromkeys(roots))[-2:]
    rounds, sources = [], {}
    for root in roots:
        # Gate metadata selects evidence; Val tasks, scores and traces stay out.
        if protocol.store.read_json(f"{root}/gate.json")["status"] != "rejected":
            continue
        # Warmup records may omit a separate editing parent. Async rounds retain
        # it explicitly because their branches and consolidation can use different K.
        edit_ref = f"{root}/editing_parent_state.json"
        if not protocol.store.exists(edit_ref):
            edit_ref = f"{root}/parent_state.json"
        parent = protocol.store.read_json(edit_ref)
        original = (parent.get("skill") or {}).get("content", "")
        generation = protocol.store.read_json(f"{root}/branch_generation.json")
        documents = {row["branch_id"]: row["content"] for row in generation["branches"]}

        def results(ref):
            rows = [episode_result_from_dict(r) for r in protocol.store.read_json(ref)]
            if any(row.split != Split.TRAIN for row in rows):
                raise ValueError("negative evidence must come only from TRAIN replay")
            return rows

        baseline = results(f"{root}/train/results.json")
        replay = {
            name: results(f"{root}/replays/{name}/results.json") for name in documents
        }
        selection = select_common_gain_tasks(baseline, replay, k=2, direction=-1)
        protocol.store.ensure_json(f"{destination}/{root}/selection.json", selection)
        indexed = {
            name: {(row.task_id, row.replicate_index): row for row in rows}
            for name, rows in {"baseline": baseline, **replay}.items()
        }

        def project(row):
            return training_evidence(protocol.benchmark.project_evidence(row)).payload

        tasks = []
        for selected in selection["selected"]:
            keys = [(selected["task_id"], rep) for rep in selected["replicate_indices"]]
            evidence = {
                "baseline": [project(indexed["baseline"][key]) for key in keys],
                "branches": [
                    {
                        "branch_id": branch["branch_id"],
                        "rollouts": [
                            project(indexed[branch["branch_id"]][key]) for key in keys
                        ],
                    }
                    for branch in selected["branches"]
                ],
            }
            modifications = []
            for branch in selected["branches"]:
                if branch["delta"] >= 0:
                    continue
                name = branch["branch_id"]
                modified = documents[name]
                # Normalize terminal newlines only for diffing: appending a rule
                # must not make an unchanged old final line look newly modified.
                changes = changed_spans(
                    original.rstrip("\n") + "\n",
                    modified.rstrip("\n") + "\n",
                    prefix=f"{root}/{selected['task_id']}/{name}",
                )
                if not changes:
                    continue
                modifications.append(
                    {
                        "branch_id": name,
                        "modified": modified,
                        "task_delta": branch["delta"],
                        "changes": changes,
                    }
                )
                sources.update(
                    {
                        change["change_id"]: {
                            "candidate_id": root,
                            "round_id": root,
                            "task_id": selected["task_id"],
                            "branch_id": name,
                            "common_gain": selected["common_gain"],
                            "task_delta": branch["delta"],
                            **change,
                        }
                        for change in changes
                    }
                )
            tasks.append(
                {
                    "task_id": selected["task_id"],
                    "common_gain": selected["common_gain"],
                    "modifications": modifications,
                    "replay_evidence": replay_summary(evidence),
                }
            )
        rounds.append(
            {
                "candidate_id": root,
                "round_id": root,
                "editing_parent_ref": edit_ref,
                "original": original,
                "tasks": tasks,
            }
        )
    protocol.store.ensure_json(
        f"{destination}/sources.json",
        {
            "source_mode": "recent_rejected_common_regression_tasks",
            "gain_direction": -1,
            "round_roots": roots,
            "rounds": rounds,
            "max_candidates": 2,
            "top_k_per_round": 2,
        },
    )
    if not sources:
        result = {"content": "", "reason": "no_changed_guidance_in_recent_rejections"}
    else:
        collected = protocol.method.updater.call(
            f"{destination}/recent_rejected_negative",
            system=RECENT_REJECTED_NEGATIVE,
            payload={"rounds": rounds},
            validator=lambda value: checked(
                recent_rejected_negative_check, value, sources=sources
            ),
        )
        expanded = {
            "changes": [
                {**sources[row["change_id"]], "summary": row["summary"]}
                for row in collected["changes"]
            ]
        }
        protocol.store.ensure_json(f"{destination}/source_id_summaries.json", collected)
        protocol.store.ensure_json(f"{destination}/changes.json", expanded)
        result = {
            "content": "\n\n".join(
                dict.fromkeys(row["summary"].strip() for row in collected["changes"])
            )
        }
    result["content"] = truncate_knowledge(
        result["content"], protocol.method.updater.knowledge_max_chars
    )
    protocol.store.ensure_json(f"{destination}/result.json", result)
    if result["content"]:
        protocol.store.write_text(f"{destination}/NEGATIVE_SKILL.md", result["content"])
    return result
