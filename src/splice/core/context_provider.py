"""Read-only method guidance prepared before each acting-model call."""

from typing import Any, Protocol


class TurnContextProvider(Protocol):
    def fork(self) -> "TurnContextProvider": ...

    def prepare(
        self,
        messages: list[dict[str, Any]],
        *,
        last_action: str | None = None,
        turn_index: int | None = None,
    ) -> str: ...

    def trace(self) -> list[dict[str, Any]]: ...


def prepare_turn_messages(context, messages, *, turn_index=None):
    provider = context.turn_provider
    if provider is None:
        prepare = getattr(context.tools, "prepare_turn", None)
        if prepare is None:
            return messages
        guidance = prepare(messages)
    else:
        guidance = provider.prepare(
            messages,
            last_action=context.metadata.get("last_action"),
            **({"turn_index": turn_index} if turn_index is not None else {}),
        )
    if not guidance:
        return messages
    conversation = [dict(message) for message in messages]
    if conversation and conversation[0]["role"] == "system":
        conversation[0]["content"] = conversation[0]["content"] + "\n\n" + guidance
    else:
        conversation.insert(0, {"role": "system", "content": guidance})
    return conversation
