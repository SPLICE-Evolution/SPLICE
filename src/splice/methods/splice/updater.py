"""Shared-rollout branches and improvement-based consolidation of one SkillDoc."""

import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace

from ...core.serialization import to_primitive
from . import prompts
from .contracts import (
    SCHEMAS,
    OutputContractError,
    checked,
    consolidation_check,
    document_check,
    normalize_proposal_sources,
    prompt_check,
    proposal_check,
)
from .document import (
    REPRESENTATION,
    changes_between,
    files_from_skill,
    truncate_knowledge,
    unified_diff,
)
from .evidence import training_evidence, unique_input_contracts
from .presentation import (
    EVIDENCE_ENCODING,
    execution_event_view,
    pack_text,
    replay_event_view,
)

PROPOSAL_OUTPUT_CONTRACT = """

## Required proposal response contract

Return one JSON object with all three fields: "proposal" (string), "sources"
(array of supplied attempt ID strings), and "rationale" (a nonempty string).
This output contract remains required for every prompt variation. An empty
proposal still includes "sources": [] and a rationale explaining why no
supported proposal is available. Do not invent source IDs or fill missing
evidence with unsupported guidance.
"""


class SpliceUpdater:
    representation = REPRESENTATION

    def __init__(
        self,
        client,
        *,
        store,
        editor,
        workers=4,
        max_output_tokens=12000,
        branch_max_chars=6000,
        knowledge_max_chars=6000,
        max_strategy_chars=None,
        generation_guidance="",
    ):
        if any(
            type(n) is not int or n <= 0
            for n in (workers, max_output_tokens, branch_max_chars, knowledge_max_chars)
        ):
            raise ValueError("SPLICE budgets must be positive integers")
        if max_strategy_chars is not None and (
            type(max_strategy_chars) is not int or max_strategy_chars <= 0
        ):
            raise ValueError("max_strategy_chars must be null or a positive integer")
        self.client, self.store, self.editor = client, store, editor
        self.workers, self.max_output_tokens = workers, max_output_tokens
        self.branch_max_chars = branch_max_chars
        self.knowledge_max_chars = knowledge_max_chars
        self.max_strategy_chars = max_strategy_chars
        self.generation_note = (
            "\n\n## Task-Specific Guidance\n\n" + generation_guidance.strip()
            if generation_guidance.strip()
            else ""
        )

    def output_schema(self, root):
        stage = root.rsplit("/", 1)[-1]
        schema = deepcopy(SCHEMAS[stage])
        if stage == "doc_edit":
            schema["properties"]["content"]["maxLength"] = self.branch_max_chars
        elif stage == "prompt_revision" and self.max_strategy_chars is not None:
            fields = schema["properties"]["prompts"]["items"]["properties"]
            fields["strategy"] = {
                **fields["strategy"],
                "maxLength": self.max_strategy_chars,
            }
        return schema

    def call(self, root, **request):
        self.store.write_json(f"{root}/status.json", {"status": "running"})
        try:
            result = self._call(root, **request)
        except Exception as exc:
            self.store.write_json(
                f"{root}/status.json",
                {
                    "status": "failed",
                    "stage": root,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            raise
        self.store.write_json(f"{root}/status.json", {"status": "completed"})
        return result

    def _call(self, root, *, system, payload, validator, evidence=()):
        output_schema = self.output_schema(root)
        proposal_stage = root.rsplit("/", 1)[-1] == "doc_propose"
        if proposal_stage:
            # Restate the fixed output contract after the generated strategy;
            # retain the strategy, complete evidence and original validator.
            system += PROPOSAL_OUTPUT_CONTRACT
        payload = to_primitive(payload)
        if evidence:
            packed, shared = pack_text([to_primitive(row.payload) for row in evidence])
            evidence = [
                replace(row, payload=value)
                for row, value in zip(evidence, packed, strict=True)
            ]
            if shared:
                payload["shared_evidence_texts"] = shared
                system += EVIDENCE_ENCODING
        request = dict(
            system=system,
            payload=payload,
            evidence=to_primitive(evidence),
            max_output_tokens=self.max_output_tokens,
            output_schema=output_schema,
        )
        # Evidence and final outputs are scientific artifacts, not a call cache.
        # An interrupted round is rerun by its protocol from a complete boundary.
        self.store.write_json(f"{root}/request.json", request)
        started = time.monotonic()
        result = self.client.complete(
            system=system,
            payload=payload,
            validator=validator,
            evidence=evidence,
            stage=root,
            max_output_tokens=self.max_output_tokens,
            output_schema=output_schema,
        )
        self.store.write_json(f"{root}/response.json", result)
        self.store.write_json(
            f"{root}/timing.json", {"seconds": time.monotonic() - started}
        )
        return result

    def _proposal_validator(self, root, sources):
        def validate(value):
            try:
                effective, mappings = normalize_proposal_sources(value, sources)
            except OutputContractError as error:
                return [str(error)]
            errors = checked(proposal_check, effective, sources=sources)
            if mappings and not errors:
                self.store.write_json(
                    f"{root}/source_normalization.json",
                    {
                        "original_sources": value["sources"],
                        "mappings": mappings,
                    },
                )
                value["sources"] = effective["sources"]
            return errors

        return validate

    def prepare_generation(self, *, parent, experiences, views, step):
        root = f"joint/step_{step:04d}"
        best = files_from_skill(parent.skill)
        evidence = {row.attempt_id: training_evidence(row) for row in experiences}
        if len(evidence) != len(experiences):
            raise ValueError("duplicate training attempt IDs")
        branch_ids = [v["branch_id"] for v in views]
        if len(branch_ids) < 2 or len(set(branch_ids)) != len(branch_ids):
            raise ValueError("at least two unique branches are required")
        if not experiences or any(v["attempt_ids"] != list(evidence) for v in views):
            raise ValueError(
                "all branches must receive the same complete ordered batch"
            )
        self.store.write_json(f"{root}/views.json", views)
        strategy_prompt = prompts.DIRECTIONAL_PROMPT
        if self.max_strategy_chars is not None:
            strategy_prompt += f"\n\nEach strategy must be at most {self.max_strategy_chars} characters."
        strategies = self.call(
            f"{root}/prompt_revision",
            system=strategy_prompt,
            payload={
                "initial_strategy": prompts.INITIAL_STRATEGY + self.generation_note,
                "branch_ids": branch_ids,
            },
            validator=lambda r: checked(
                prompt_check, r, branch_ids, max_strategy_chars=self.max_strategy_chars
            ),
        )["prompts"]
        return root, best, evidence, strategies

    def generate(self, *, parent, experiences, views, step, group_statistics=None):
        root, best, raw, strategies = self.prepare_generation(
            parent=parent,
            experiences=experiences,
            views=views,
            step=step,
        )
        evidence = {
            key: replace(
                row,
                payload={
                    **execution_event_view(row.payload),
                    **(
                        {"group_statistics": group_statistics[key]}
                        if group_statistics is not None
                        else {}
                    ),
                },
            )
            for key, row in raw.items()
        }

        def generate(pair):
            view, strategy = pair
            supplied = [evidence[s] for s in view["attempt_ids"]]
            branch_root = f"{root}/branches/{view['branch_id']}"
            system = (
                strategy["strategy"]
                + prompts.TRAINING_REFERENCE_NOTE
                + self.generation_note
            )
            self.store.write_text(f"{branch_root}/prompt.md", system)
            proposal = self.call(
                f"{branch_root}/doc_propose",
                system=system,
                payload={
                    "branch_id": view["branch_id"],
                    "current_skill": best["SKILL.md"],
                    "max_chars": self.branch_max_chars,
                },
                evidence=supplied,
                validator=self._proposal_validator(
                    f"{branch_root}/doc_propose", sources=view["attempt_ids"]
                ),
            )
            if proposal["proposal"].strip():
                edited = self.call(
                    f"{branch_root}/doc_edit",
                    system=prompts.DOC_EDIT + self.generation_note,
                    payload={"proposal": proposal, "max_chars": self.branch_max_chars},
                    evidence=supplied,
                    validator=lambda r: checked(
                        document_check, r, max_chars=self.branch_max_chars
                    ),
                )
            else:
                edited = {
                    "content": "",
                    "rationale": "No supported branch proposal; replay with an empty doc",
                }
                self.store.write_json(f"{branch_root}/doc_edit/skipped.json", edited)
            # Full replacement, including empty content: never inherit best on replay.
            edited = {
                **edited,
                "content": truncate_knowledge(
                    edited["content"], self.knowledge_max_chars
                ),
            }
            files = {"SKILL.md": edited["content"]}
            self.materialize(f"{branch_root}/directory", files)
            self.store.write_text(
                f"{branch_root}/proposal.diff", unified_diff(best, files)
            )
            return {
                "branch_id": view["branch_id"],
                "strategy": strategy["strategy"],
                "visible_attempt_ids": view["attempt_ids"],
                "source_attempt_ids": sorted(set(proposal["sources"])),
                "actor_input_contracts": unique_input_contracts(supplied),
                "content": edited["content"],
                "proposal": proposal,
                "changes": changes_between(best, files),
                "rationale": edited["rationale"],
            }

        with ThreadPoolExecutor(max_workers=min(self.workers, len(views))) as pool:
            branches = list(pool.map(generate, zip(views, strategies, strict=True)))
        return {
            "prompts": strategies,
            "branches": branches,
            "representation": self.representation,
        }

    def finalize(self, *, parent, generation, selection, pairs, step):
        root = f"joint/step_{step:04d}"
        best = files_from_skill(parent.skill)
        tasks = [r["task_id"] for r in selection["selected"]]
        if (
            len(set(tasks)) != len(tasks)
            or [p.payload["task_id"] for p in pairs] != tasks
        ):
            raise ValueError(
                "consolidation must contain exactly the selected improvement tasks"
            )
        relevant = {
            branch["branch_id"] for pair in pairs for branch in pair.payload["branches"]
        }
        branches = [b for b in generation["branches"] if b["branch_id"] in relevant]
        docs = {b["branch_id"]: b["content"] for b in branches}
        selected = {
            **{k: selection[k] for k in ("k", "ranking", "score_metric")},
            "selected": [pair.payload["selection"] for pair in pairs],
        }
        self.store.write_json(f"{root}/selected_tasks.json", selected)
        self.store.write_json(f"{root}/raw_selected_pairs.json", pairs)
        evidence = replay_event_view(pairs)
        if pairs:
            proposal = self.call(
                f"{root}/consolidation_propose",
                system=prompts.CONSOLIDATION_PROPOSE
                + (
                    "\nReplay evidence and candidate edits originate from source_knowledge. "
                    "original_best is the latest accepted knowledge and may differ. "
                    "Apply supported changes to original_best, preserving its useful "
                    "independent content; do not replace it with an older knowledge candidate."
                    if "source_knowledge" in generation
                    else ""
                ),
                payload={
                    "original_best": best["SKILL.md"],
                    **(
                        {"source_knowledge": generation["source_knowledge"]}
                        if "source_knowledge" in generation
                        else {}
                    ),
                    "branch_docs": docs,
                    "branch_proposals": {
                        b["branch_id"]: b["proposal"] for b in branches
                    },
                    "selection": selected,
                },
                evidence=evidence,
                validator=lambda r: checked(consolidation_check, r),
            )
        else:
            proposal = {
                "proposal": "",
                "rationale": "No task has a positive common gain with majority support",
            }
            self.store.write_json(
                f"{root}/consolidation_propose/skipped.json", proposal
            )
        self.store.write_json(f"{root}/consolidation_proposal.json", proposal)
        has_proposal = bool(proposal["proposal"].strip())
        if has_proposal:
            if self.editor is None:
                raise ValueError("standalone consolidation requires a file editor")
            edited = self.editor.edit(
                root=f"{root}/consolidation_edit",
                system=prompts.CONSOLIDATION_EDIT,
                original_best=best["SKILL.md"],
                proposal=proposal,
                evidence=evidence,
            )
        else:
            edited = {
                "content": best["SKILL.md"],
                "rationale": "No supported addition; preserve best",
                "completed": True,
                "model_turns": 0,
                "tool_calls": 0,
            }
            self.store.write_json(f"{root}/consolidation_edit/skipped.json", edited)
        edited = {
            **edited,
            "content": truncate_knowledge(edited["content"], self.knowledge_max_chars),
        }
        candidate = {"SKILL.md": edited["content"]}
        changes = changes_between(best, candidate)
        self.materialize(f"{root}/candidate", candidate)
        self.store.write_text(f"{root}/candidate.diff", unified_diff(best, candidate))
        application = {
            "changes": changes,
            "rationale": edited["rationale"],
            "proposal_ref": f"{root}/consolidation_proposal.json",
            "editor_completed": edited["completed"],
            "document_changed": bool(changes),
        }
        self.store.write_json(f"{root}/feedback.json", proposal)
        self.store.write_json(f"{root}/edit_application.json", application)
        self.store.write_text(
            f"{root}/feedback.md", self.feedback_text(proposal, edited)
        )
        metrics = {
            "best_chars": len(best["SKILL.md"]),
            "branch_count": len(generation["branches"]),
            "distinct_prompt_count": len(
                {b["strategy"] for b in generation["branches"]}
            ),
        }
        metrics.update(
            representation=self.representation,
            selection_basis="majority_pairwise_common_gain",
            score_metric=selection["score_metric"],
            selected_improvements=len(tasks),
            has_consolidation_proposal=has_proposal,
            consolidation_proposal_chars=len(proposal["proposal"]),
            editor_completed=edited["completed"],
            editor_model_turns=edited["model_turns"],
            editor_tool_calls=edited["tool_calls"],
            document_changed=bool(changes),
            candidate_chars=len(edited["content"]),
            candidate_entry_chars=len(edited["content"]),
            candidate_file_count=1,
        )
        self.store.write_json(f"{root}/metrics.json", metrics)
        return candidate, {
            "artifact_root": root,
            "representation": self.representation,
            "prompts": generation["prompts"],
            "branches": generation["branches"],
            "selection": selected,
            "feedback": proposal,
            "consolidation_proposal": proposal,
            "edit_application": application,
            "metrics": metrics,
            "changes": changes,
            "rationale": edited["rationale"],
        }

    def materialize(self, root, files):
        self.store.write_json(f"{root}/manifest.json", {"paths": sorted(files)})
        for path, content in files.items():
            self.store.write_text(f"{root}/files/{path}", content)

    @staticmethod
    def feedback_text(proposal, edited):
        return "\n".join(
            [
                "# Consolidation proposal",
                "",
                proposal["proposal"],
                "",
                "## Rationale",
                "",
                proposal["rationale"],
                "",
                "## Final editor",
                "",
                edited["rationale"],
                "",
            ]
        )
