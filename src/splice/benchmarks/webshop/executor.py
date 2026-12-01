"""Official WebShop reset(session=...) and four-value step boundary."""

from __future__ import annotations

import json
import random
import re
import threading
import time
from copy import copy
from pathlib import Path
from typing import Any, Callable, Protocol

from ...core.context_tools import tool_feedback
from ...core.environment_feedback import (
    ENVIRONMENT_OUTCOME_SCHEMA,
    validate_environment_outcome,
)
from ...core.models import (
    AgentContext,
    EpisodeResult,
    MethodState,
    TaskSpec,
)
from ...runtime.inference import OpenAICompatibleClient
from ...runtime.inference.context import complete_with_context
from .query import validate_instruction

WEBSHOP_INSTRUCTIONS = (
    "You control the WebShop text environment. You may briefly explain "
    "your decision before choosing an action. End your response with "
    "exactly one admissible action, formatted as:\n"
    "<action>search[concise query]</action>\n"
    "or:\n"
    "<action>click[exact admissible label]</action>\n"
    "Do not emit text after </action>. Never invent a click label."
)


class WebShopPolicy(Protocol):
    def act(
        self,
        *,
        task: TaskSpec,
        observation: str,
        history: tuple[dict[str, Any], ...],
        context: AgentContext,
        state: MethodState,
        step_index: int,
        admissible_actions: tuple[str, ...],
    ) -> str: ...


class WebShopAction(str):
    """String-compatible action carrying the underlying model turn."""

    def __new__(
        cls,
        action: str,
        *,
        model_response: str,
        reasoning_content: str,
        finish_reason: str | None,
        system_prompt: str,
        user_prompt: str,
        started_at_ms: int,
        ended_at_ms: int,
        request_ref: str | None = None,
    ) -> WebShopAction:
        instance = str.__new__(cls, action)
        instance.model_response = model_response
        instance.reasoning_content = reasoning_content
        instance.finish_reason = finish_reason
        instance.system_prompt = system_prompt
        instance.user_prompt = user_prompt
        instance.started_at_ms = started_at_ms
        instance.ended_at_ms = ended_at_ms
        instance.request_ref = request_ref
        return instance


EnvironmentFactory = Callable[[TaskSpec], Any]

_ACTION_TAG_PATTERN = re.compile(
    r"<action>\s*(search|click)\[([^\]\r\n]+)\]\s*</action>\s*\Z",
    flags=re.IGNORECASE,
)


class OpenAIWebShopPolicy:
    """Text-action policy for the official WebShop environment."""

    def __init__(
        self,
        *,
        client: OpenAICompatibleClient,
        history_turns: int = 2,
        max_output_tokens: int = 512,
    ) -> None:
        self.client = client
        self.history_turns = history_turns
        self.max_output_tokens = max_output_tokens

    def input_contract(self) -> dict[str, Any]:
        """Public facts about base requests, not hidden environment state."""
        return {
            "instructions": WEBSHOP_INSTRUCTIONS,
            "base_request": "Current goal, observation, admissible actions and recent interaction records; method context or tools may supply additional information.",
            "configured_recent_interaction_window": self.history_turns,
            "retained_interaction_fields": ["action", "reward"],
            "rejected_interaction_fields": [
                "model_response",
                "parse_status",
                "error_code",
            ],
            "failed_interactions_consume_history_slots": True,
            "previous_action_response_text_retained": True,
            "response_retention_scope": "parser_rejections_only",
            "max_output_tokens_per_model_call": self.max_output_tokens,
        }

    def act(
        self,
        *,
        task: TaskSpec,
        observation: str,
        history: tuple[dict[str, Any], ...],
        context: AgentContext,
        state: MethodState,
        step_index: int,
        admissible_actions: tuple[str, ...],
    ) -> str:
        del state
        instruction = str(
            task.public_payload.get("instruction")
            or context.metadata.get("webshop_instruction")
            or ""
        ).strip()
        available = ["search[query] — replace query with a concise product query"]
        available.extend(f"click[{label}]" for label in admissible_actions)
        recent_history = [
            {
                "action": row.get("action"),
                "reward": row.get("reward"),
                **(
                    {
                        key: row.get(key)
                        for key in ("model_response", "parse_status", "error_code")
                    }
                    if row.get("parse_status") == "invalid_action"
                    else {}
                ),
            }
            for row in history
            if row.get("type") == "interaction"
        ][-self.history_turns :]
        response_protocol = WEBSHOP_INSTRUCTIONS
        system_parts = [
            response_protocol,
            context.system,
            context.skill,
            context.retrieval,
        ]
        system_prompt = "\n\n".join(part for part in system_parts if part.strip())
        user_prompt = (
            f"Goal:\n{instruction}\n\n"
            f"Step: {step_index + 1}\n\n"
            "Admissible actions:\n- "
            + "\n- ".join(available)
            + "\n\nRecent actions:\n"
            + json.dumps(
                recent_history,
                ensure_ascii=False,
            )
            + f"\n\nCurrent observation:\n{observation}"
        )
        started_at_ms = _epoch_ms()
        from dataclasses import replace

        context = replace(
            context,
            metadata={
                **context.metadata,
                "last_action": recent_history[-1]["action"] if recent_history else None,
            },
        )
        result = complete_with_context(
            self.client,
            context=context,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            max_output_tokens=self.max_output_tokens,
        )
        ended_at_ms = _epoch_ms()
        action = _extract_action(
            result.content,
            admissible_actions=admissible_actions,
        )
        return WebShopAction(
            action,
            model_response=result.content,
            reasoning_content=result.reasoning_content,
            finish_reason=result.finish_reason,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            started_at_ms=started_at_ms,
            ended_at_ms=ended_at_ms,
            request_ref=result.request_ref,
        )


def _extract_action(
    text: str,
    *,
    admissible_actions: tuple[str, ...],
) -> str:
    starts = tuple(re.finditer(r"<action>", text, flags=re.IGNORECASE))
    if not starts:
        return ""
    tagged = _ACTION_TAG_PATTERN.fullmatch(text[starts[-1].start() :])
    if tagged is None:
        return ""
    action_name = tagged.group(1).casefold()
    argument = " ".join(tagged.group(2).split()).strip()
    if not argument:
        return ""
    if action_name == "search":
        # Text WebShop omits the attribute index used by this internal shortcut.
        # Passing it through raises TypeError instead of consuming an invalid turn.
        if argument.split(" ", 1)[0].casefold() == "<a>":
            return ""
        return f"search[{argument}]"
    by_normalized_label = {
        _normalize_label(label): label for label in admissible_actions
    }
    canonical = by_normalized_label.get(_normalize_label(argument))
    return f"click[{canonical}]" if canonical is not None else ""


def _normalize_label(value: str) -> str:
    return " ".join(value.split()).strip().casefold()


def _clickable_labels(
    environment: Any,
) -> tuple[str, ...]:
    target = getattr(environment, "unwrapped", environment)
    raw = target.get_available_actions()
    labels = []
    seen = set()
    for value in raw.get("clickables") or ():
        label = str(value).strip()
        normalized = _normalize_label(label)
        if not label or normalized == "search" or normalized in seen:
            continue
        seen.add(normalized)
        labels.append(label)
    return tuple(labels)


class WebShopGymExecutor:
    def __init__(
        self,
        *,
        environment_factory: EnvironmentFactory,
        policy: WebShopPolicy,
        max_steps: int = 15,
    ) -> None:
        self.environment_factory = environment_factory
        self.policy = policy
        self.max_steps = max_steps

    @staticmethod
    def _reset(environment: Any, task: TaskSpec) -> tuple[str, dict]:
        session_id = str(task.public_payload.get("session_id") or task.task_id)
        session: str | int = int(session_id) if session_id.isdigit() else session_id
        observation, info = environment.reset(session=session)
        return str(observation), dict(info or {})

    @staticmethod
    def _step(environment: Any, action: str) -> tuple[str, float, bool, dict]:
        observation, reward, done, info = environment.step(action)
        return str(observation), float(reward), bool(done), dict(info or {})

    def execute(
        self,
        *,
        benchmark: str,
        task: TaskSpec,
        context: AgentContext,
        state: MethodState,
        step: int,
        replicate_index: int,
        attempt_id: str,
        output_dir: Path,
    ) -> EpisodeResult:
        del benchmark
        environment = self.environment_factory(task)
        history: list[dict[str, Any]] = []
        reward = 0.0
        done = False
        info: dict[str, Any] = {}
        try:
            observation, reset_info = self._reset(environment, task)
            if "webshop_instruction" in context.metadata:
                validate_instruction(
                    context.metadata["webshop_instruction"],
                    ({"observation": observation},),
                )
            if reset_info:
                history.append(
                    {
                        "type": "reset",
                        "observation": observation,
                        "info": reset_info,
                    }
                )
            for step_index in range(self.max_steps):
                admissible_actions = _clickable_labels(environment)
                decision = self.policy.act(
                    task=task,
                    observation=observation,
                    history=tuple(history),
                    context=context,
                    state=state,
                    step_index=step_index,
                    admissible_actions=admissible_actions,
                )
                action = str(decision).strip()
                tool_started_at_ms = _epoch_ms()
                next_observation, reward, done, info = self._step(
                    environment,
                    action,
                )
                tool_ended_at_ms = _epoch_ms()
                interaction = {
                    "type": "interaction",
                    "step": step_index,
                    "observation": observation,
                    "admissible_actions": list(admissible_actions),
                    "action": action,
                    "reward": reward,
                    "next_observation": next_observation,
                    "done": done,
                    "environment_info": dict(info),
                    "environment_accepted": None,
                    "tool_started_at_ms": tool_started_at_ms,
                    "tool_ended_at_ms": tool_ended_at_ms,
                }
                if isinstance(decision, WebShopAction):
                    interaction.update(
                        {
                            "model_response": (decision.model_response),
                            "reasoning_content": (decision.reasoning_content),
                            "finish_reason": decision.finish_reason,
                            "request_ref": decision.request_ref,
                            "parse_status": "valid_action"
                            if action
                            else "invalid_action",
                            "output_truncated": decision.finish_reason == "length",
                            "target_system_prompt": (decision.system_prompt),
                            "target_user_prompt": (decision.user_prompt),
                            "turn_started_at_ms": (decision.started_at_ms),
                            "model_ended_at_ms": decision.ended_at_ms,
                            "turn_ended_at_ms": tool_ended_at_ms,
                        }
                    )
                if not action:
                    interaction["error_code"] = "invalid_action"
                guidance = tool_feedback(
                    context,
                    name=action.split("[", 1)[0] or "webshop",
                    output=next_observation,
                    failed=not bool(action),
                    step=step_index,
                )
                history.append(interaction)
                observation = next_observation + ("\n\n" + guidance if guidance else "")
                if done:
                    break
        finally:
            close = getattr(environment, "close", None)
            if callable(close):
                close()
        output_dir.mkdir(parents=True, exist_ok=True)
        trajectory_path = output_dir / f"{attempt_id}.json"
        import json

        trajectory_path.write_text(
            json.dumps(history, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        success = reward >= 1.0
        evaluation_ts_ms = _epoch_ms()
        model_turns = [
            row
            for row in history
            if row.get("type") == "interaction" and row.get("target_system_prompt")
        ]
        describe_input = getattr(self.policy, "input_contract", None)
        return EpisodeResult(
            attempt_id=attempt_id,
            task_id=task.task_id,
            split=task.split,
            step=step,
            replicate_index=replicate_index,
            hard=float(success),
            soft=reward,
            valid_for_scoring=True,
            valid_for_learning=True,
            trajectory=tuple(history),
            feedback={
                "final_reward": reward,
                "done": done,
                "environment_info": info,
                "environment_outcome": validate_environment_outcome(
                    {
                        "schema": ENVIRONMENT_OUTCOME_SCHEMA,
                        "source": "environment",
                        "benchmark": "webshop",
                        "attempt_id": attempt_id,
                        "task_id": task.task_id,
                        "score": reward,
                        "score_min": 0.0,
                        "score_max": 1.0,
                        "objective_success": success,
                        "completion_reason": "environment_done"
                        if done
                        else "action_budget_exhausted",
                        "valid_for_learning": True,
                    }
                ),
            },
            artifact_refs=(trajectory_path.name,),
            metadata={
                "steps": len(
                    [row for row in history if row.get("type") == "interaction"]
                ),
                "terminated": done,
                "evaluation_ts_ms": evaluation_ts_ms,
            },
            agent_context={
                "input_contract": {
                    **(describe_input() if callable(describe_input) else {}),
                    "max_turns": self.max_steps,
                },
                "target_system_prompt": (
                    model_turns[0]["target_system_prompt"] if model_turns else ""
                ),
                "target_user_prompts": [
                    row["target_user_prompt"] for row in model_turns
                ],
            },
            final_observable_action=(history[-1].get("action") if history else None),
        )


def official_environment_factory(
    *,
    expected_goal_count: int | None = None,
    catalog_seed: int = 233,
    **make_kwargs: Any,
) -> EnvironmentFactory:
    """Build one reusable official WebShop environment per rollout thread."""

    try:
        import gym
        import web_agent_site.envs  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "WebShop execution requires the official WebShop environment"
        ) from exc

    environment_kwargs = {
        "observation_mode": "text_rich",
        **make_kwargs,
    }
    local = threading.local()
    initialization_lock = threading.Lock()
    shared_server: Any | None = None
    initialization_error: str | None = None

    def create(task: TaskSpec) -> Any:
        nonlocal initialization_error, shared_server
        del task
        environment = getattr(local, "environment", None)
        if environment is None:
            with initialization_lock:
                if initialization_error is not None:
                    raise RuntimeError(initialization_error)
                if shared_server is None:
                    try:
                        # Upstream seeds goal shuffling only after generating
                        # random prices and price constraints. Fix those too so
                        # independent model runs and resumes see identical tasks.
                        rng_state = random.getstate()
                        try:
                            random.seed(catalog_seed)
                            environment = gym.make(
                                "WebAgentTextEnv-v0",
                                **environment_kwargs,
                            )
                        finally:
                            random.setstate(rng_state)
                        if expected_goal_count is not None:
                            observed = _official_goal_count(environment)
                            if observed != expected_goal_count:
                                raise RuntimeError(
                                    "official WebShop environment loaded "
                                    f"{observed} goals, expected "
                                    f"{expected_goal_count}; check full-data "
                                    "paths and human-goal filtering"
                                )
                        shared_server = _official_server(environment)
                        # The pinned scorer handles synthetic option dictionaries
                        # through dict.items(), then compares (name, value) pairs
                        # against purchased values. Use its supported value-list
                        # representation, as human goals already do. Instructions,
                        # target products, prices, goal order and weights stay intact.
                        for goal in shared_server.goals:
                            options = goal.get("goal_options")
                            if isinstance(options, dict):
                                goal["goal_options"] = list(options.values())
                    except Exception as exc:
                        if environment is not None:
                            close = getattr(environment, "close", None)
                            if callable(close):
                                close()
                        initialization_error = (
                            "official WebShop environment initialization "
                            f"failed with {type(exc).__name__}: {exc}"
                        )
                        raise RuntimeError(initialization_error) from exc
                else:
                    environment = gym.make(
                        "WebAgentTextEnv-v0",
                        server=_isolated_server(shared_server),
                        **environment_kwargs,
                    )
            local.environment = environment
        return environment

    return create


def _isolated_server(server: Any) -> Any:
    """Share the product catalog and search index, but isolate rollout sessions.

    Numeric session IDs select official goals, so concurrent replicates must
    keep those IDs while owning separate mutable server state.
    """

    isolated = copy(server)
    isolated.user_sessions = {}
    isolated.search_time = 0
    isolated.render_time = 0
    isolated.sample_time = 0
    isolated.assigned_instruction_text = None
    return isolated


def _official_server(environment: Any) -> Any:
    unwrapped = getattr(environment, "unwrapped", environment)
    server = getattr(unwrapped, "server", None)
    if server is None:
        raise RuntimeError("official WebShop environment does not expose a server")
    return server


def _official_goal_count(environment: Any) -> int:
    server = _official_server(environment)
    goals = getattr(server, "goals", None)
    if not isinstance(goals, list):
        raise RuntimeError("official WebShop environment does not expose server.goals")
    return len(goals)


def _epoch_ms() -> int:
    return time.time_ns() // 1_000_000
