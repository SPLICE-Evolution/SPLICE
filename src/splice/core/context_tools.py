"""Read-only method tools. A fresh session belongs to each rollout attempt."""

from typing import Any, Protocol


class ContextTools(Protocol):
    definitions: tuple[dict[str, Any], ...]
    namespace: str

    def fork(self) -> "ContextTools": ...
    def call(self, name: str, arguments: dict[str, Any]) -> str: ...
    def trace(self) -> dict[str, Any]: ...
    def record_model_turn(self, request: dict[str, Any], response: Any) -> None: ...
    def observe_tool_result(
        self, *, name: str, output: str, failed: bool, step: int
    ) -> str: ...


def tool_names(tools: ContextTools) -> set[str]:
    return {t["function"]["name"] for t in tools.definitions}


def tool_feedback(context, *, name, output, failed, step):
    """Read optional frozen decision guidance after an observable tool result."""
    if context.tools is None:
        return ""
    return context.tools.observe_tool_result(
        name=name, output=output, failed=failed, step=step
    )
