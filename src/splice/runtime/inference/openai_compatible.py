"""Dependency-free OpenAI-compatible chat-completions client."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from ..errors import (
    DistillationContractError,
    DistillationProviderBlocked,
    InferenceContextLengthError,
    InferenceResponseError,
    InferenceTransportError,
)
from .context_budget import context_overflow, fit_rejected_request


@dataclass(frozen=True, slots=True)
class OpenAICompatibleConfig:
    base_url: str
    model: str
    api_key: str = "EMPTY"
    timeout_seconds: float = 900.0
    temperature: float = 1.0
    top_p: float | None = None
    top_k: int | None = None
    max_output_tokens: int = 16_384
    max_tokens_field: str = "max_completion_tokens"
    enable_thinking: bool | None = None
    transport_retries: int = 2
    context_window: int | None = None
    context_retries: int = 2

    def __post_init__(self) -> None:
        if not self.base_url.strip() or not self.model.strip():
            raise ValueError("base_url and model must be non-empty")
        if self.max_tokens_field not in {
            "max_tokens",
            "max_completion_tokens",
        }:
            raise ValueError("unsupported max token field")
        if self.timeout_seconds <= 0 or self.max_output_tokens <= 0:
            raise ValueError("inference limits must be positive")
        if self.transport_retries < 0:
            raise ValueError("transport_retries cannot be negative")
        if self.context_retries < 0:
            raise ValueError("context_retries cannot be negative")
        if self.context_window is not None and self.context_window <= 1:
            raise ValueError("context window must leave room for input and output")
        if self.top_p is not None and not 0.0 <= self.top_p <= 1.0:
            raise ValueError("top_p must be in [0, 1]")
        if self.top_k is not None and self.top_k == 0:
            raise ValueError("top_k cannot be zero")

    @classmethod
    def from_mapping(
        cls,
        payload: dict[str, Any],
    ) -> "OpenAICompatibleConfig":
        return cls(
            base_url=str(payload["base_url"]),
            model=str(
                payload.get("model_id") or payload.get("model") or payload["name"]
            ),
            api_key=str(payload.get("api_key") or "EMPTY"),
            timeout_seconds=float(payload.get("timeout_seconds", 900)),
            temperature=float(payload.get("temperature", 1.0)),
            top_p=_optional_float(payload.get("top_p")),
            top_k=_optional_int(payload.get("top_k")),
            max_output_tokens=int(payload.get("max_output_tokens", 16_384)),
            max_tokens_field=str(
                payload.get(
                    "max_tokens_field",
                    "max_completion_tokens",
                )
            ),
            enable_thinking=(
                bool(payload["enable_thinking"])
                if payload.get("enable_thinking") is not None
                else None
            ),
            transport_retries=int(payload.get("transport_retries", 2)),
            context_window=_optional_int(payload.get("context_window")),
            context_retries=int(payload.get("context_retries", 2)),
        )


@dataclass(frozen=True, slots=True)
class ChatResult:
    content: str
    finish_reason: str
    reasoning_content: str = ""
    tool_calls: tuple[dict[str, Any], ...] = ()
    input_tokens: int | None = None
    output_tokens: int | None = None
    raw: dict[str, Any] | None = None
    request_ref: str | None = None


Transport = Callable[[dict[str, Any]], dict[str, Any]]


class OpenAICompatibleClient:
    def __init__(
        self,
        config: OpenAICompatibleConfig,
        *,
        transport: Transport | None = None,
        allow_budget_reduction: bool = False,
    ) -> None:
        self.config = config
        self.transport = transport
        if allow_budget_reduction:
            raise ValueError(
                "Output reservations cannot be reduced; fit eligible input history instead"
            )

    def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
        output_schema: dict[str, Any] | None = None,
        seed: int | None = None,
        stop: Sequence[str] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        enable_thinking: bool | None = None,
        timeout_seconds: float | None = None,
    ) -> ChatResult:
        output = (
            self.config.max_output_tokens
            if max_output_tokens is None
            else max_output_tokens
        )
        if type(output) is not int or output <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        if (
            self.config.context_window is not None
            and output >= self.config.context_window
        ):
            raise InferenceContextLengthError(
                "Output reservation exhausts the context window"
            )
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": (
                self.config.temperature if temperature is None else temperature
            ),
            self.config.max_tokens_field: (
                self.config.max_output_tokens
                if max_output_tokens is None
                else max_output_tokens
            ),
        }
        for key, value in (
            ("top_p", self.config.top_p),
            ("top_k", self.config.top_k),
        ):
            if value is not None:
                payload[key] = value
        request_enable_thinking = (
            self.config.enable_thinking if enable_thinking is None else enable_thinking
        )
        if request_enable_thinking is not None:
            payload["chat_template_kwargs"] = {
                "enable_thinking": request_enable_thinking
            }
        if json_mode:
            payload["response_format"] = (
                {
                    "type": "json_schema",
                    "json_schema": {"name": "method_output", "schema": output_schema},
                }
                if output_schema is not None
                else {"type": "json_object"}
            )
        if seed is not None:
            payload["seed"] = seed
        if stop is not None:
            payload["stop"] = list(stop)
        if tools:
            payload["tools"] = list(tools)
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if parallel_tool_calls is not None:
            payload["parallel_tool_calls"] = parallel_tool_calls
        raw = self._complete_with_retry(
            payload,
            timeout_seconds=timeout_seconds,
        )
        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices:
            raise InferenceTransportError("chat completion returned no choices")
        choice = choices[0]
        if not isinstance(choice, dict):
            raise InferenceTransportError("chat completion choice is not an object")
        message = choice.get("message")
        if not isinstance(message, dict):
            raise InferenceTransportError("chat completion returned no message")
        usage = raw.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        raw_tool_calls = message.get("tool_calls") or []
        if not isinstance(raw_tool_calls, list) or any(
            not isinstance(call, dict)
            or not isinstance(call.get("id"), str)
            or not isinstance(call.get("function"), dict)
            or not isinstance(call["function"].get("name"), str)
            or not isinstance(call["function"].get("arguments"), str)
            for call in raw_tool_calls
        ):
            raise InferenceResponseError("malformed tool calls", response=raw)
        tool_calls = tuple(raw_tool_calls)
        return ChatResult(
            content=_message_text(message.get("content")),
            finish_reason=str(choice.get("finish_reason") or ""),
            reasoning_content=_message_text(message.get("reasoning_content")),
            tool_calls=tool_calls,
            input_tokens=_optional_int(usage.get("prompt_tokens")),
            output_tokens=_optional_int(usage.get("completion_tokens")),
            raw=raw,
        )

    def _complete_with_retry(
        self,
        payload: dict[str, Any],
        *,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise InferenceTransportError("chat completion deadline expired")
        deadline = (
            None if timeout_seconds is None else time.monotonic() + timeout_seconds
        )
        last_error: Exception | None = None
        request_payload = dict(payload)
        retries_remaining = self.config.transport_retries
        retry_index = 0
        attempts = 0
        context_attempts = 0
        truncations = []
        while True:
            remaining = _remaining_seconds(deadline)
            if remaining is not None and remaining <= 0:
                raise InferenceTransportError(
                    f"chat completion timed out after {timeout_seconds:g} seconds"
                ) from last_error
            attempts += 1
            try:
                raw = (
                    self.transport(request_payload)
                    if self.transport is not None
                    else self._request(
                        request_payload,
                        timeout_seconds=remaining,
                    )
                )
                if not isinstance(raw, dict):
                    raise InferenceTransportError(
                        "chat completion returned a non-object"
                    )
                if deadline is not None and time.monotonic() >= deadline:
                    raise InferenceTransportError(
                        f"chat completion timed out after {timeout_seconds:g} seconds"
                    )
                if truncations:
                    raw = {**raw, "_context_budget": {"history_edits": truncations}}
                return raw
            except (OSError, InferenceTransportError) as exc:
                last_error = exc
                if context_overflow(exc) is not None:
                    if context_attempts >= self.config.context_retries:
                        break
                    fitted = fit_rejected_request(
                        request_payload,
                        exc,
                        context_window=self.config.context_window,
                        output_tokens=request_payload[self.config.max_tokens_field],
                    )
                    request_payload, edits = fitted
                    truncations.extend(edits)
                    context_attempts += 1
                    continue
                if (
                    isinstance(exc, InferenceHTTPError)
                    and exc.status not in {408, 429}
                    and exc.status < 500
                ):
                    break
                if retries_remaining <= 0:
                    break
                delay = min(2**retry_index, 4)
                remaining = _remaining_seconds(deadline)
                if remaining is not None:
                    if remaining <= 0:
                        break
                    delay = min(delay, remaining)
                time.sleep(delay)
                retry_index += 1
                retries_remaining -= 1
        assert last_error is not None
        error_type = (
            InferenceContextLengthError
            if context_overflow(last_error) is not None
            else InferenceTransportError
        )
        raise error_type(
            f"chat completion failed after {attempts} attempts: {last_error}"
        ) from last_error

    def _request(
        self,
        payload: dict[str, Any],
        *,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        endpoint = self.config.base_url.rstrip("/") + "/chat/completions"
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(
                request,
                timeout=(
                    self.config.timeout_seconds
                    if timeout_seconds is None
                    else min(self.config.timeout_seconds, timeout_seconds)
                ),
            ) as response:
                decoded = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read(16_384).decode(
                "utf-8",
                errors="replace",
            )
            raise InferenceHTTPError(exc.code, detail) from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise InferenceTransportError(
                "chat completion returned invalid JSON"
            ) from exc
        if not isinstance(decoded, dict):
            raise InferenceTransportError("chat completion response is not an object")
        return decoded


class InferenceHTTPError(InferenceTransportError):
    def __init__(self, status, detail):
        self.status = status
        super().__init__(f"chat completion HTTP {status}: {detail}")


Validator = Callable[[dict[str, Any]], Sequence[str]]


class StructuredJSONClient:
    """JSON contract wrapper with bounded repair attempts."""

    def __init__(
        self,
        client: OpenAICompatibleClient,
        *,
        contract_retries: int = 2,
        strict_output: bool = True,
    ) -> None:
        if contract_retries < 0:
            raise ValueError("contract_retries cannot be negative")
        self.client = client
        self.contract_retries = contract_retries
        self.strict_output = strict_output

    def complete(
        self,
        *,
        system: str,
        payload: dict[str, Any],
        validator: Validator | None = None,
        max_output_tokens: int | None = None,
        output_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        response_metadata: dict | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise InferenceTransportError("structured JSON deadline expired")
        deadline = (
            None if timeout_seconds is None else time.monotonic() + timeout_seconds
        )
        previous: str | dict[str, Any] | None = None
        last_error: Exception | None = None
        for attempt in range(self.contract_retries + 1):
            remaining = _remaining_seconds(deadline)
            if remaining is not None and remaining <= 0:
                raise InferenceTransportError(
                    f"structured JSON timed out after {timeout_seconds:g} seconds"
                ) from last_error
            request_payload = dict(payload)
            if attempt and last_error is not None:
                request_payload["contract_repair"] = {
                    "error": str(last_error),
                    "previous_response": previous,
                }
            result = self.client.complete(
                messages=[
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": json.dumps(
                            request_payload,
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                    },
                ],
                max_output_tokens=max_output_tokens,
                json_mode=True,
                **({"temperature": temperature} if temperature is not None else {}),
                **(
                    {"output_schema": output_schema}
                    if output_schema is not None
                    else {}
                ),
                **({"timeout_seconds": remaining} if remaining is not None else {}),
            )
            if deadline is not None and time.monotonic() >= deadline:
                raise InferenceTransportError(
                    f"structured JSON timed out after {timeout_seconds:g} seconds"
                )
            previous = result.content
            if response_metadata is not None:
                response_metadata.setdefault("responses", []).append(
                    {
                        "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens,
                        "finish_reason": result.finish_reason,
                        "content": result.content,
                    }
                )
            if result.finish_reason in {
                "content_filtered",
                "content_filter",
                "guardrail_intervened",
                "refusal",
            }:
                # A provider-stopped tool response can still be a JSON object.
                # Never accept its partial arguments as a complete method update.
                raise DistillationProviderBlocked(
                    f"provider stopped the structured response: {result.finish_reason}"
                )
            if result.finish_reason != "stop":
                last_error = ValueError(
                    f"structured response did not finish: {result.finish_reason}"
                )
                continue
            try:
                decoded = (
                    json.loads(result.content)
                    if self.strict_output
                    else _json_object(result.content)
                )
                if not isinstance(decoded, dict):
                    raise ValueError("structured response must be an object")
            except (json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                continue
            # Internal validator errors are programming failures, not retry signals.
            reasons = tuple(validator(decoded)) if validator is not None else ()
            if reasons:
                last_error = ValueError("; ".join(str(row) for row in reasons))
                continue
            return decoded
        assert last_error is not None
        raise DistillationContractError(
            f"model did not satisfy JSON response contract: {last_error}"
        ) from last_error


def _remaining_seconds(deadline: float | None) -> float | None:
    return None if deadline is None else max(0.0, deadline - time.monotonic())


def _json_object(text: str) -> dict[str, Any]:
    value = text.strip()
    if value.startswith("```"):
        first_newline = value.find("\n")
        last_fence = value.rfind("```")
        if first_newline >= 0 and last_fence > first_newline:
            value = value[first_newline + 1 : last_fence].strip()
    decoded = json.loads(value)
    if not isinstance(decoded, dict):
        raise ValueError("structured response is not an object")
    return decoded


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "".join(parts)
    return str(content or "")


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)
