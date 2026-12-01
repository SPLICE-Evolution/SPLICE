"""Sampling and negative provenance for independently sized SPLICE phases."""

import random
from dataclasses import replace
from difflib import SequenceMatcher, unified_diff

from ..core.models import BatchSpec, SkillState, Split
from ..core.serialization import episode_result_from_dict, to_primitive
from ..methods.splice.document import REPRESENTATION, files_from_skill
from ..methods.splice.evidence import training_evidence
from ..methods.splice.negative import summarize_worst_edits
from .joint_selection import select_common_gain_tasks
from .splice_joint_evolution import selected_replay_pairs


def empty_knowledge(state, phase):
    return replace(
        state,
        skill=SkillState(
            version=f"splice-phase{phase:04d}-knowledge-initial",
            content="",
            entries=({"path": "SKILL.md", "content": ""},),
            metadata={"representation": REPRESENTATION},
        ),
    )


def stream_batch(benchmark, task_ids, *, cursor, size, seed, replicates, role):
    """Consume one role's shuffled task stream with explicit full-batch tail padding."""
    if len(set(task_ids)) != len(task_ids) or len(task_ids) < size:
        raise ValueError("adaptive sampling needs distinct tasks and a full batch")
    epoch, offset = divmod(cursor, len(task_ids))
    ordered = list(task_ids)
    random.Random(seed + (epoch + 1) * 1000).shuffle(ordered)
    chosen = ordered[offset : offset + size]
    padding = ordered[: size - len(chosen)]
    next_cursor = cursor + len(chosen)
    ids = tuple(chosen + padding)
    batch = BatchSpec(
        batch_id=f"{benchmark}-{role}-epoch{epoch + 1:04d}-offset{offset:04d}",
        split=Split.TRAIN,
        task_ids=ids,
        seed=seed + (epoch + 1) * 1000 + offset,
        replicate_count=replicates,
    )
    return batch, next_cursor, padding


def record_knowledge_revision(store, *, parent, candidate, root):
    """Retain actual before/after text without an LLM or evaluation feedback."""
    before = files_from_skill(parent.skill) if parent.skill else {"SKILL.md": ""}
    after = files_from_skill(candidate.skill) if candidate.skill else {"SKILL.md": ""}
    store.ensure_json(
        f"{root}/knowledge_revision.json",
        {
            "round_id": root.rsplit("/", 1)[-1],
            "original_version": parent.skill.version if parent.skill else None,
            "modified_version": candidate.skill.version if candidate.skill else None,
            "original": before["SKILL.md"],
            "modified": after["SKILL.md"],
            "diff": "\n".join(
                unified_diff(
                    before["SKILL.md"].splitlines(),
                    after["SKILL.md"].splitlines(),
                    fromfile="best/SKILL.md",
                    tofile="candidate/SKILL.md",
                    lineterm="",
                )
            ),
        },
    )


def collect_phase_negative(protocol, *, parent, roots, destination, draft=False):
    """Summarize shared regressions after two consecutive non-improving rounds."""
    if len(roots) != 2 or len(set(roots)) != 2:
        raise ValueError("negative collection requires two distinct stalled rounds")
    original = files_from_skill(parent.skill)["SKILL.md"] if parent.skill else ""
    editing_original = None
    rounds = []
    for root in roots:
        saved = protocol.store.read_json(f"{root}/parent_state.json")
        if (not draft and saved["model"] != to_primitive(parent)["model"]) or (
            saved["skill"] != to_primitive(parent)["skill"]
        ):
            raise ValueError("negative source differs from the frozen model or best")
        status = protocol.store.read_json(f"{root}/gate.json")["status"]
        if status not in {"rejected", "no_update"}:
            raise ValueError("negative sources must be completed non-improving rounds")
        edit_ref = f"{root}/editing_parent_state.json"
        editing = (
            protocol.store.read_json(edit_ref)
            if protocol.store.exists(edit_ref)
            else saved
        )
        edit_text = editing["skill"]["content"] if editing["skill"] else ""
        if editing_original is not None and edit_text != editing_original:
            raise ValueError("stalled rounds must share their actual editing seed")
        editing_original = edit_text
        generation = protocol.store.read_json(f"{root}/branch_generation.json")
        documents = {row["branch_id"]: row["content"] for row in generation["branches"]}

        def results(path):
            rows = [episode_result_from_dict(r) for r in protocol.store.read_json(path)]
            if any(row.split != Split.TRAIN for row in rows):
                raise ValueError("negative evidence must come only from TRAIN replay")
            return rows

        baseline = results(f"{root}/train/results.json")
        replay = {
            name: results(f"{root}/replays/{name}/results.json") for name in documents
        }
        selection = select_common_gain_tasks(baseline, replay, k=1, direction=-1)
        round_id = root.rsplit("/", 1)[-1]
        protocol.store.ensure_json(
            f"{destination}/{round_id}/selection.json", selection
        )
        pairs = selected_replay_pairs(
            baseline,
            replay,
            selection,
            project=lambda row: (
                training_evidence(protocol.benchmark.project_evidence(row)).payload
            ),
        )
        tasks = []
        for selected, pair in zip(selection["selected"], pairs, strict=True):
            modifications = []
            for row in selected["branches"]:
                name = row["branch_id"]
                modified = documents[name]
                if row["delta"] >= 0 or modified == edit_text:
                    continue
                diff = list(
                    unified_diff(
                        edit_text.splitlines(),
                        modified.splitlines(),
                        fromfile="best/SKILL.md",
                        tofile=f"{name}/SKILL.md",
                        lineterm="",
                    )
                )
                # A deletion alone cannot supply guidance for a negative teacher.
                if not any(
                    line.startswith("+")
                    and not line.startswith("+++")
                    and line[1:].strip()
                    for line in diff
                ):
                    continue
                modifications.append(
                    {
                        "branch_id": name,
                        "modified": modified,
                        "diff": "\n".join(diff),
                        "task_delta": row["delta"],
                        "changes": changed_spans(
                            edit_text,
                            modified,
                            prefix=f"{round_id}/{selected['task_id']}/{name}",
                        ),
                    }
                )
            if modifications:
                tasks.append(
                    {
                        "task_id": selected["task_id"],
                        "common_gain": selected["common_gain"],
                        "modifications": modifications,
                        "replay_evidence": pair.payload,
                    }
                )
        rounds.append({"round_id": round_id, "round_root": root, "tasks": tasks})
    protocol.store.ensure_json(
        f"{destination}/sources.json",
        {
            "round_roots": roots,
            "model": parent.model,
            "original": original,
            "editing_original": editing_original,
            "rounds": rounds,
            "gain_direction": -1,
            "top_k_per_round": 1,
        },
    )
    return summarize_worst_edits(
        protocol.method.updater,
        original=editing_original,
        rounds=rounds,
        root=destination,
    )


def changed_spans(original, modified, *, prefix):
    """Assign source IDs to actual added/replaced spans; pure deletions yield none."""
    before, after = (
        original.splitlines(keepends=True),
        modified.splitlines(keepends=True),
    )
    changes = []
    for tag, i, j, a, b in SequenceMatcher(
        None, before, after, autojunk=False
    ).get_opcodes():
        new = "".join(after[a:b]).strip()
        if tag not in {"insert", "replace"} or not new:
            continue
        if " ".join(new.casefold().split()) in " ".join(original.casefold().split()):
            continue
        changes.append(
            {
                "change_id": f"{prefix}/change{len(changes) + 1:03d}",
                "before_quote": "".join(before[i:j]).strip(),
                "after_quote": new,
            }
        )
    return changes
