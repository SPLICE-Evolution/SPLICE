"""Expose method tools and preserve each intermediate model request/response."""

import json

from ...core.context_provider import prepare_turn_messages


def complete_with_context(client, *, context, messages, terminal_tool=None, **options):
    messages = prepare_turn_messages(context, messages)
    if context.tools is None:
        return client.complete(messages=messages, **options)
    if not context.tools.definitions and terminal_tool is None:
        request = {"messages": list(messages), **options}
        response = client.complete(**request)
        context.tools.record_model_turn(request, response)
        return response
    conversation = list(messages)
    instruction = (
        "Use the provided method tools as instructed. When finished, "
        "return the task's required answer or action format."
    )
    if conversation and conversation[0]["role"] == "system":
        conversation[0] = {
            **conversation[0],
            "content": conversation[0]["content"] + "\n\n" + instruction,
        }
    else:
        conversation.insert(0, {"role": "system", "content": instruction})
    for round_index in range(9):
        definitions = context.tools.definitions if round_index < 8 else ()
        if terminal_tool is not None:
            definitions = (
                *(
                    {**t, "function": {**t["function"], "strict": True}}
                    for t in definitions
                ),
                terminal_tool,
            )
        request = {
            "messages": list(conversation),
            "tools": definitions,
            **(
                {"tool_choice": "required", "parallel_tool_calls": False}
                if terminal_tool is not None
                else {}
            ),
            **options,
        }
        response = client.complete(**request)
        context.tools.record_model_turn(request, response)
        if terminal_tool is not None and response.tool_calls:
            if len(response.tool_calls) != 1:
                raise ValueError("actor violated the single function call contract")
            if (
                response.tool_calls[0]["function"]["name"]
                == terminal_tool["function"]["name"]
            ):
                return response
        if not response.tool_calls:
            return response
        conversation.append(
            {
                "role": "assistant",
                "content": response.content,
                "tool_calls": list(response.tool_calls),
            }
        )
        for call in response.tool_calls:
            function = call["function"]
            try:
                arguments = json.loads(function["arguments"])
                if not isinstance(arguments, dict):
                    raise ValueError("tool arguments must be an object")
                output = context.tools.call(function["name"], arguments)
            except (ValueError, KeyError, TypeError) as exc:
                output = f"[method tool error: {exc}]"
                record_error = getattr(context.tools, "record_tool_error", None)
                if record_error is not None:
                    output = record_error(call, output)
            conversation.append(
                {"role": "tool", "tool_call_id": call["id"], "content": output}
            )
    raise ValueError(
        "model continued requesting method tools after the tool budget was exhausted"
    )
