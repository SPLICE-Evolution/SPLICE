"""Qwen3.5 chat-template inputs and token-native tool response parsing."""

from __future__ import annotations

import json
import re


def template_messages(messages):
    """HF templates require argument mappings; API conversations use JSON strings."""
    result = []
    for message in messages:
        message = dict(message)
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = dict(call["function"])
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("chat-template tool arguments must be an object")
                function["arguments"] = arguments
                calls.append({**call, "function": function})
            message["tool_calls"] = calls
        result.append(message)
    return result


def parse_tool_calls(text, *, tools, index):
    """Parse the XML format specified by the pinned Qwen3.5 chat template.

    Malformed model output remains ordinary text for benchmark scoring. Parsing
    never changes the raw output token sequence captured for policy training.
    """
    blocks = list(re.finditer(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL))
    if not blocks or len(blocks) != text.count("<tool_call>"):
        return text, ()
    schemas = {
        tool["function"]["name"]: tool["function"].get("parameters", {})
        for tool in tools
        if tool.get("type") == "function" and "function" in tool
    }
    calls = []
    for offset, block in enumerate(blocks):
        function = re.fullmatch(
            r"\s*<function=([^<>\s]+)>(.*?)</function>\s*",
            block.group(1),
            re.DOTALL,
        )
        if function is None:
            return text, ()
        name, body = function.groups()
        properties = schemas.get(name, {}).get("properties", {})
        arguments = {}
        consumed = 0
        for parameter in re.finditer(
            r"<parameter=([^<>\s]+)>(.*?)</parameter>", body, re.DOTALL
        ):
            key, value = parameter.groups()
            if body[consumed : parameter.start()].strip() or key in arguments:
                return text, ()
            consumed = parameter.end()
            # Remove only the template's delimiter newlines, preserving code indentation.
            value = value.removeprefix("\n").removesuffix("\n")
            kind = properties.get(key, {}).get("type", "string")
            if kind in ("integer", "number", "boolean", "array", "object", "null"):
                try:
                    value = json.loads(value.lower() if kind == "boolean" else value)
                except ValueError:
                    pass  # The tool executor reports invalid arguments to the agent.
            arguments[key] = value
        if body[consumed:].strip():
            return text, ()
        calls.append(
            {
                "id": f"turn{index:04d}-call{offset:02d}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        )
    return re.sub(
        r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL
    ).strip(), tuple(calls)
