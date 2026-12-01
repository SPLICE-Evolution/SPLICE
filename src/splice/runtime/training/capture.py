"""Token-native SGLang generation with exact, attempt-scoped capture."""

from __future__ import annotations

import json
import urllib.request
from threading import Lock

from ...artifacts import ArtifactStore
from ...core.rollouts import current_attempt, model_call_count, record_model_call
from ..errors import InferenceTransportError
from ..inference import ChatResult, OpenAICompatibleConfig
from .chat import parse_tool_calls, template_messages
from .records import PolicyRollout, TurnTrace


class TokenGenerationClient:
    def __init__(
        self,
        *,
        config: OpenAICompatibleConfig,
        tokenizer,
        tokenizer_revision: str,
        policy_version: str,
        store: ArtifactStore,
        transport=None,
        capture_prefix: str = "training/capture",
        evaluation_config=None,
        strict_budget=False,
        draft=False,
    ):
        self.config, self.tokenizer = config, tokenizer
        self.evaluation_config = evaluation_config
        self.tokenizer_revision, self.policy_version = (
            tokenizer_revision,
            policy_version,
        )
        self.store, self.transport = store, transport
        self.capture_prefix = capture_prefix
        self.strict_budget = strict_budget
        self.draft = draft
        self._lock, self._active = Lock(), 0
        self._indices: dict[str, int] = {}

    def bind(self, *, policy_version: str, base_url: str):
        """Called after the backend acknowledges a complete weight activation."""
        from dataclasses import replace

        with self._lock:
            if self._active:
                raise RuntimeError("cannot switch policy while generation is active")
            self.policy_version = policy_version
            self.config = replace(self.config, base_url=base_url)

    def complete(
        self,
        *,
        messages,
        max_output_tokens=None,
        temperature=None,
        seed=None,
        enable_thinking=False,
        tools=(),
        tool_choice=None,
        json_mode=False,
    ):
        if enable_thinking:
            raise ValueError("task-model training uses non-thinking generation")
        if tool_choice not in (None, "auto"):
            raise ValueError(
                "token-native task generation supports automatic tool selection"
            )
        attempt = current_attempt()
        if seed is None:
            seed = (
                int(attempt.context.metadata.get("rollout_seed", attempt.seed))
                if attempt.context.metadata.get("rollout_role") == "evaluation"
                else attempt.seed + model_call_count()
            )
        with self._lock:
            if not self.draft and attempt.policy_version != self.policy_version:
                raise ValueError(
                    "attempt policy does not match the activated generation policy"
                )
            directory = f"{self.capture_prefix}/{attempt.attempt_id}"
            if directory not in self._indices:
                existing = self.store.path(directory).glob("request_*.json")
                self._indices[directory] = max(
                    (int(path.stem[8:]) for path in existing), default=0
                )
            self._indices[directory] += 1
            index = self._indices[directory]
            self._active += 1
        try:
            return self._generate(
                messages=messages,
                tools=tools,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                seed=seed,
                json_mode=json_mode,
                directory=directory,
                index=index,
                sampling_config=(
                    self.evaluation_config
                    if self.evaluation_config is not None
                    and attempt.context.metadata.get("rollout_role")
                    not in ("policy", "reward_probe")
                    else self.config
                ),
            )
        finally:
            with self._lock:
                self._active -= 1

    def _generate(
        self,
        *,
        messages,
        tools,
        temperature,
        max_output_tokens,
        seed,
        json_mode,
        directory,
        index,
        sampling_config,
    ):
        template = {
            "add_generation_prompt": True,
            "enable_thinking": False,
            **({"tools": list(tools)} if tools else {}),
        }
        formatted_messages = template_messages(messages)
        prompt_ids = tuple(
            self.tokenizer.apply_chat_template(
                formatted_messages, tokenize=True, return_dict=False, **template
            )
        )
        rendered = self.tokenizer.apply_chat_template(
            formatted_messages, tokenize=False, **template
        )
        # Match the chat client's context-overflow handling: preserve every
        # prompt token and reduce only the completion budget, with one-token
        # headroom. A prompt that already fills the window is an invalid request.
        available = sampling_config.context_window - len(prompt_ids) - 1
        if available <= 0:
            raise InferenceTransportError(
                "input exhausts the task model context window"
            )
        requested_output = (
            sampling_config.max_output_tokens
            if max_output_tokens is None
            else max_output_tokens
        )
        if self.strict_budget and requested_output > available:
            raise InferenceTransportError(
                "input plus requested completion exceeds the frozen context budget"
            )
        sampling = {
            "temperature": sampling_config.temperature
            if temperature is None
            else temperature,
            "max_new_tokens": min(requested_output, available),
            "sampling_seed": seed,
        }
        for key in ("top_p", "top_k"):
            value = getattr(sampling_config, key)
            if value is not None:
                sampling[key] = value
        if json_mode:
            sampling["json_schema"] = json.dumps({"type": "object"})
        request = {
            "input_ids": list(prompt_ids),
            "sampling_params": sampling,
            "return_logprob": True,
        }
        # Qwen's tool template serializes mappings in insertion order. Preserve
        # that order so teacher-forcing can reproduce the actual student input.
        self.store.write_text(
            f"{directory}/request_{index:06d}.json",
            json.dumps(
                {
                    "policy_version": self.policy_version,
                    "messages": messages,
                    "tools": list(tools),
                    "template": template,
                    "context_window": sampling_config.context_window,
                    "requested_output_tokens": requested_output,
                    "logprob_semantics": "original_model_before_sampling_filters",
                    "request": request,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )
        raw = self.request(request, policy_version=self.policy_version)
        self.store.write_json(f"{directory}/response_{index:06d}.json", raw)
        meta = raw["meta_info"]
        logprobs = meta.get("output_token_logprobs")
        if not isinstance(logprobs, list) or not logprobs:
            raise ValueError("SGLang response has no actual output token logprobs")
        logged_ids = tuple(int(row[1]) for row in logprobs)
        output_ids = tuple(raw.get("output_ids", logged_ids))
        if output_ids != logged_ids:
            raise ValueError("SGLang output IDs differ from the token logprob sequence")
        reason = meta.get("finish_reason", {})
        reason = (
            str(reason.get("type", "")) if isinstance(reason, dict) else str(reason)
        )
        text = str(raw["text"])
        trace = TurnTrace(
            prompt_ids=prompt_ids,
            output_ids=output_ids,
            output_logprobs=tuple(float(row[0]) for row in logprobs),
            loss_mask=(1,) * len(output_ids),
            policy_version=raw.get("splice_policy_version", self.policy_version),
            tokenizer_revision=self.tokenizer_revision,
            finish_reason=reason,
            rendered_prompt=rendered,
            generated_text=text,
        )
        reference = self.store.write_json(f"{directory}/turn_{index:06d}.json", trace)
        record_model_call(reference)
        content, calls = (
            parse_tool_calls(text, tools=tools, index=index) if tools else (text, ())
        )
        return ChatResult(
            content=content,
            finish_reason=reason,
            tool_calls=calls,
            input_tokens=len(prompt_ids),
            output_tokens=len(output_ids),
            raw=raw,
        )

    def request(self, payload, *, policy_version):
        """Send an exact generation or teacher-forcing request to the active pool."""
        with self._lock:
            if policy_version != self.policy_version:
                raise ValueError("request belongs to a different active policy")
            self._active += 1
        try:
            return self.transport(payload) if self.transport else self._request(payload)
        finally:
            with self._lock:
                self._active -= 1

    def _request(self, payload):
        base_url = self.config.base_url.rstrip("/")
        if base_url.endswith("/v1"):
            base_url = base_url[:-3]
        request = urllib.request.Request(
            base_url + "/generate",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
        )
        with urllib.request.urlopen(
            request, timeout=self.config.timeout_seconds
        ) as response:
            return json.loads(response.read())


def rollout_from_episode(
    episode, *, store: ArtifactStore, reward_metric: str
) -> PolicyRollout:
    if reward_metric not in {"hard", "soft"}:
        raise ValueError("policy reward metric must be hard or soft")
    if not episode.valid_for_scoring or not episode.valid_for_learning:
        raise ValueError("invalid episodes cannot enter a GRPO training group")
    identity = episode.metadata["rollout_identity"]
    references = episode.metadata.get("policy_turn_refs", ())
    if not references:
        raise ValueError("episode has no exact policy token capture")
    return PolicyRollout(
        attempt_id=episode.attempt_id,
        task_id=episode.task_id,
        group_id=identity["group_id"],
        replicate_index=episode.replicate_index,
        policy_version=identity["policy_version"],
        skill_version=identity["skill_version"],
        reward=float(getattr(episode, reward_metric)),
        success=episode.hard >= 1.0,
        turns=tuple(TurnTrace.from_mapping(store.read_json(ref)) for ref in references),
    )
