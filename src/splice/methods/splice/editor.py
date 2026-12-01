"""Edit one candidate SkillDoc; the protocol owns complete-boundary recovery."""

import json
import re
import time

from ...core.serialization import to_primitive
from .contracts import OutputContractError, checked, document_check, meaningful
from .presentation import EVIDENCE_ENCODING, pack_text


def tool(name, description, **fields):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    key: {"type": "string", "description": desc}
                    for key, desc in fields.items()
                },
                "required": list(fields),
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    tool("Read", "Read the current candidate file.", path="Use SKILL.md."),
    tool(
        "Edit",
        "Replace one exact, uniquely matching passage in the candidate file. Read again if the passage cannot be located.",
        path="Use SKILL.md.",
        old_text="The exact passage to replace; must match once.",
        new_text="Replacement text; may be empty to remove the passage.",
    ),
    tool(
        "Write",
        "Write the complete candidate file, for initial creation or substantial reorganization.",
        path="Use SKILL.md.",
        content="Complete Markdown content.",
    ),
    tool(
        "Finish",
        "Finish editing and submit the saved candidate file.",
        rationale="Briefly explain the changes or why the original was kept.",
    ),
]


class EditorBudgetExhausted(RuntimeError):
    """Recoverable model-output failure: budget ended without a valid draft."""

    recoverable_output_failure = True

    def __init__(self, message, *, stage=None, draft_ref=None, validation_errors=()):
        super().__init__(message)
        self.stage = stage
        self.draft_ref = draft_ref
        self.validation_errors = tuple(validation_errors)


class EditorToolError(ValueError):
    pass


def _text_finish_call(content, turn):
    """Accept only the complete, case-sensitive expression Finish + one JSON object."""
    if not isinstance(content, str):
        return None
    match = re.fullmatch(r"\s*Finish\s+(\{.*\})\s*", content, flags=re.DOTALL)
    if match is None:
        return None

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate tool argument")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError("non-JSON tool argument: " + value)

    try:
        args = json.loads(
            match[1], object_pairs_hook=unique_object, parse_constant=reject_constant
        )
    except ValueError:
        return None
    if set(args) != {"rationale"} or not isinstance(args["rationale"], str):
        return None
    return {
        "id": f"text-finish-{turn}",
        "type": "function",
        "function": {
            "name": "Finish",
            "arguments": json.dumps(args, ensure_ascii=False),
        },
    }


class SkillDocFileEditor:
    def __init__(
        self, client, *, store, max_turns=16, max_output_tokens=12000, debug=False
    ):
        self.client, self.store = client, store
        self.debug = debug
        self.max_turns, self.max_output_tokens = max_turns, max_output_tokens
        if min(self.max_turns, self.max_output_tokens) <= 0:
            raise ValueError("editor call budgets must be positive")

    def edit(self, *, root, **request):
        self.store.write_json(f"{root}/status.json", {"status": "running"})
        try:
            result = self._edit(root=root, **request)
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
        self.store.write_json(
            f"{root}/status.json",
            {
                "status": "completed",
                "completion_mode": result.get("completion_mode", "native_finish"),
                "model_finished": result.get("model_finished", True),
                "budget_exhausted": result.get("budget_exhausted", False),
            },
        )
        return result

    def _edit(self, *, root, system, original_best, proposal, evidence):
        started = time.monotonic()
        packed, shared = pack_text(to_primitive(evidence))
        payload = {
            "candidate_path": "SKILL.md",
            "proposal": proposal,
            "method_evidence": packed,
        }
        if shared:
            payload["shared_evidence_texts"] = shared
            system += EVIDENCE_ENCODING
        request = dict(
            system=system,
            payload=payload,
            original_best=original_best,
            tools=TOOLS,
            max_turns=self.max_turns,
            max_output_tokens=self.max_output_tokens,
        )
        # Preserve the full supplied evidence independently of optional debug logs.
        self.store.write_json(f"{root}/request.json", request)
        target = f"{root}/workspace/SKILL.md"
        content = original_best
        self.store.write_text(target, content)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        tool_count = 0
        incomplete = False
        for index in range(self.max_turns):
            model_request = dict(
                messages=messages, tools=TOOLS, max_output_tokens=self.max_output_tokens
            )
            response = self.client.complete(**model_request)
            if self.debug:
                self.store.write_json(
                    f"{root}/debug/turn_{index + 1:03d}.json",
                    {
                        "request": model_request,
                        "response": response,
                    },
                )
            if response.finish_reason not in {"stop", "tool_calls"}:
                # Even syntactically valid JSON can be only a truncated tool call.
                incomplete = True
                messages.append(
                    {
                        "role": "user",
                        "content": "The previous response did not finish. Return complete tool calls "
                        "within the output budget; no changes from it were applied.",
                    }
                )
                continue
            incomplete = False
            assistant = {"role": "assistant", "content": response.content}
            if response.tool_calls:
                assistant["tool_calls"] = list(response.tool_calls)
            messages.append(assistant)
            if not response.tool_calls:
                call = _text_finish_call(response.content, index + 1)
                if call is not None:
                    record = self._apply(
                        call, content, allow_empty=not original_best, may_finish=True
                    )
                    if record["finished"]:
                        return self._finish(
                            root,
                            content,
                            record["rationale"],
                            True,
                            index + 1,
                            tool_count,
                            started,
                            completion_mode="text_finish",
                        )
                messages.append(
                    {
                        "role": "user",
                        "content": "Use Read/Edit/Write to update SKILL.md, then call Finish with your explanation.",
                    }
                )
                continue
            failed = False
            for number, call in enumerate(response.tool_calls):
                tool_count += 1
                record = self._apply(
                    call,
                    content,
                    allow_empty=not original_best,
                    may_finish=not failed and number == len(response.tool_calls) - 1,
                )
                content = record["content"]
                self.store.write_text(target, content)
                failed |= record["is_error"]
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": record["output"],
                    }
                )
                if record["finished"]:
                    return self._finish(
                        root,
                        content,
                        record["rationale"],
                        True,
                        index + 1,
                        tool_count,
                        started,
                    )
        rationale = (
            f"System finalized the saved draft at the {self.max_turns}-turn editor "
            "budget without a model Finish; the protocol selection gate still applies."
        )
        errors = checked(
            document_check,
            {"content": content, "rationale": rationale},
            allow_empty=not original_best,
        )
        if incomplete:
            errors.append("last response was incomplete; no partial output was applied")
        budget_ref = f"{root}/budget_exhaustion.json"
        self.store.write_json(
            budget_ref,
            {
                "max_turns": self.max_turns,
                "model_finished": False,
                "validation_errors": errors,
                "draft_ref": target,
            },
        )
        if errors:
            raise EditorBudgetExhausted(
                f"{root}: no complete valid draft after {self.max_turns} turns: {errors}",
                stage=root,
                draft_ref=target,
                validation_errors=errors,
            )
        return self._finish(
            root,
            content,
            rationale,
            True,
            self.max_turns,
            tool_count,
            started,
            completion_mode="budget_auto_finalize",
            budget_ref=budget_ref,
        )

    def _finish(
        self,
        root,
        content,
        rationale,
        completed,
        turns,
        tool_count,
        started,
        *,
        completion_mode="native_finish",
        budget_ref=None,
    ):
        result = dict(
            content=content,
            rationale=rationale,
            completed=completed,
            model_turns=turns,
            tool_calls=tool_count,
            completion_mode=completion_mode,
            model_finished=completion_mode != "budget_auto_finalize",
            budget_exhausted=completion_mode == "budget_auto_finalize",
        )
        if budget_ref is not None:
            result["budget_ref"] = budget_ref
        self.store.write_json(f"{root}/response.json", result)
        self.store.write_json(
            f"{root}/timing.json", {"seconds": time.monotonic() - started}
        )
        return result

    @staticmethod
    def _apply(call, content, *, allow_empty, may_finish):
        before = content
        finished, rationale, error = False, "", False
        try:
            if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                raise EditorToolError("Tool call requires a function object")
            function = call["function"]
            if not isinstance(function.get("name"), str) or not isinstance(
                function.get("arguments"), str
            ):
                raise EditorToolError("Tool call requires a name and JSON arguments")
            name = function["name"]
            args = json.loads(function["arguments"])
            fields = {
                "Read": {"path"},
                "Edit": {"path", "old_text", "new_text"},
                "Write": {"path", "content"},
                "Finish": {"rationale"},
            }
            if (
                name not in fields
                or not isinstance(args, dict)
                or set(args) != fields[name]
            ):
                raise EditorToolError("Use the supplied tool name and argument fields.")
            if not all(isinstance(v, str) for v in args.values()):
                raise EditorToolError("Tool arguments must be text.")
            if name != "Finish" and args["path"] != "SKILL.md":
                raise EditorToolError("Only the candidate SKILL.md is available.")
            if name == "Read":
                output = content or "[SKILL.md is empty]"
            elif name == "Write":
                content, output = args["content"], "Saved SKILL.md."
            elif name == "Edit":
                if not args["old_text"] or content.count(args["old_text"]) != 1:
                    raise EditorToolError(
                        "old_text must match exactly once. Read SKILL.md and choose a unique passage, or use Write."
                    )
                content = content.replace(args["old_text"], args["new_text"], 1)
                output = "Updated SKILL.md."
            else:
                if not may_finish:
                    raise EditorToolError(
                        "Resolve earlier tool errors before finishing; Finish must be the last call."
                    )
                rationale = args["rationale"]
                if not meaningful(rationale):
                    raise EditorToolError(
                        "Explain the changes or why best was retained."
                    )
                errors = checked(
                    document_check,
                    dict(content=content, rationale=rationale),
                    allow_empty=allow_empty,
                )
                if errors:
                    raise EditorToolError("; ".join(errors))
                finished, output = True, "Submitted saved SKILL.md."
        except (json.JSONDecodeError, EditorToolError, OutputContractError) as exc:
            content, error, output = before, True, str(exc)
        return dict(
            call=call,
            before=before,
            content=content,
            output=output,
            is_error=error,
            finished=finished,
            rationale=rationale,
        )
