"""Launch SGLang for SPLICE.

By default this runs ``sglang.launch_server`` unchanged, except that ``--host``
defaults to 127.0.0.1 when none is given. No SGLang internals are imported or
modified, and there is no version requirement.

``--splice-single-tool-contract`` is consumed here and never passed to SGLang.
It makes chat requests with ``tool_choice="required"`` and
``parallel_tool_calls=false`` return at most one tool call:

- If ``ChatCompletionRequest`` already declares ``parallel_tool_calls``, SGLang's
  native handling is kept unchanged. This assumes the field has its OpenAI
  meaning: false allows at most one call.
- Otherwise the field is added, and the native JSON-schema tool-call array
  constraint is limited to ``maxItems: 1``. Only the interfaces this patch uses
  are checked; a missing one stops the launch with a diagnostic.

In this mode ``--constrained-json-disable-any-whitespace`` is also added when
the server supports it and no whitespace option was given, so unbounded JSON
whitespace cannot consume the output budget. Whitespace inside string values
is retained. Pass the option yourself to apply it without the contract.
"""

import dataclasses
import functools
import importlib
import inspect
import runpy
import sys

SINGLE_TOOL_FLAG = "--splice-single-tool-contract"
PROTOCOL_MODULE = "sglang.srt.entrypoints.openai.protocol"
SERVER_ARGS_MODULE = "sglang.srt.server_args"
_MARKER = "_splice_single_tool_contract"
_PATCH_FIELDS = ("tool_choice", "response_format", "regex", "ebnf")
_WHITESPACE_OPTIONS = (
    "--constrained-json-disable-any-whitespace",
    "--constrained-json-whitespace-pattern",
)


class SingleToolContractError(RuntimeError):
    """The installed SGLang lacks an interface the explicit contract needs."""


def _has_option(arguments, name):
    return any(arg == name or arg.startswith(name + "=") for arg in arguments)


def split_wrapper_arguments(arguments):
    """Return whether the contract was requested and the arguments for SGLang."""
    requested, forwarded = False, []
    for argument in arguments:
        if argument == SINGLE_TOOL_FLAG:
            requested = True
        elif argument.startswith(SINGLE_TOOL_FLAG + "="):
            raise SingleToolContractError(f"{SINGLE_TOOL_FLAG} takes no value")
        else:
            forwarded.append(argument)
    return requested, forwarded


def _server_argument_names():
    try:
        module = importlib.import_module(SERVER_ARGS_MODULE)
        return {field.name for field in dataclasses.fields(module.ServerArgs)}
    except Exception:  # noqa: BLE001 - only an optional safeguard depends on it
        return None


def server_arguments(arguments, *, single_tool):
    """User options take precedence; return arguments and diagnostic notes."""
    result, notes = list(arguments), []
    if not _has_option(result, "--host"):
        result.extend(["--host", "127.0.0.1"])
    if single_tool and not any(_has_option(result, n) for n in _WHITESPACE_OPTIONS):
        names = _server_argument_names()
        if names is not None and "constrained_json_disable_any_whitespace" in names:
            result.append("--constrained-json-disable-any-whitespace")
        else:
            notes.append(
                "this SGLang does not expose --constrained-json-disable-any-whitespace; "
                "JSON whitespace keeps its server default"
            )
    return result, notes


def _single_call_constraint(request, constraint):
    if (
        not isinstance(constraint, (tuple, list))
        or len(constraint) != 2
        or constraint[0] != "json_schema"
        or not isinstance(constraint[1], dict)
        or constraint[1].get("type") != "array"
    ):
        raise ValueError("Required tool calls need the native array schema")
    if request.response_format or request.regex or request.ebnf:
        raise ValueError("Single-tool calls cannot override output constraints")
    schema = constraint[1]
    limit = schema.get("maxItems")
    if type(limit) is int and limit <= 1:
        return constraint
    return ("json_schema", {**schema, "maxItems": 1})


def _patch_request(request, fields):
    original = getattr(request, "to_sampling_params", None)
    try:
        signature = inspect.signature(original)
    except (TypeError, ValueError):
        signature = None
    missing = [name for name in _PATCH_FIELDS if name not in fields]
    if signature is None or "tool_call_constraint" not in signature.parameters:
        missing.append("to_sampling_params(..., tool_call_constraint)")
    if not callable(getattr(request, "model_rebuild", None)):
        missing.append("model_rebuild")
    if missing:
        raise SingleToolContractError(
            "SGLang has no native parallel_tool_calls, and its ChatCompletionRequest "
            "lacks what the single-tool patch uses: " + ", ".join(missing)
        )
    from pydantic.fields import FieldInfo

    fields["parallel_tool_calls"] = FieldInfo(annotation=bool, default=True)
    request.model_rebuild(force=True)
    try:
        accepted = "parallel_tool_calls" in request.model_json_schema().get(
            "properties", {}
        )
    except Exception as exc:  # noqa: BLE001 - report any schema failure plainly
        raise SingleToolContractError(
            f"cannot confirm the added parallel_tool_calls field: {exc}"
        ) from exc
    if not accepted:
        raise SingleToolContractError(
            "ChatCompletionRequest did not accept the added parallel_tool_calls field"
        )

    @functools.wraps(original)
    def to_sampling_params(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        if self.tool_choice == "required" and self.parallel_tool_calls is False:
            bound.arguments["tool_call_constraint"] = _single_call_constraint(
                self, bound.arguments.get("tool_call_constraint")
            )
        return original(*bound.args, **bound.kwargs)

    request.to_sampling_params = to_sampling_params


def install_single_tool_contract(protocol=None):
    """Install the opt-in contract once; return "native" or "patched"."""
    if protocol is None:
        try:
            protocol = importlib.import_module(PROTOCOL_MODULE)
        except ImportError as exc:
            raise SingleToolContractError(
                f"{SINGLE_TOOL_FLAG} needs {PROTOCOL_MODULE}: {exc}"
            ) from exc
    request = getattr(protocol, "ChatCompletionRequest", None)
    fields = getattr(request, "model_fields", None)
    if request is None or not isinstance(fields, dict):
        raise SingleToolContractError(
            f"{SINGLE_TOOL_FLAG} needs a pydantic ChatCompletionRequest in "
            f"{PROTOCOL_MODULE}"
        )
    installed = getattr(request, _MARKER, None)
    if installed:
        return installed
    if "parallel_tool_calls" in fields:
        mode = "native"
    else:
        _patch_request(request, fields)
        mode = "patched"
    setattr(request, _MARKER, mode)
    return mode


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else list(argv)
    notes = []
    try:
        single_tool, forwarded = split_wrapper_arguments(arguments)
        if single_tool:
            mode = install_single_tool_contract()
            notes.append(
                "single-tool contract uses SGLang's native parallel_tool_calls"
                if mode == "native"
                else "single-tool contract patch installed"
            )
        forwarded, extra = server_arguments(forwarded, single_tool=single_tool)
    except SingleToolContractError as exc:
        print(f"splice sglang_server: {exc}", file=sys.stderr)
        return 2
    for note in notes + extra:
        print(f"splice sglang_server: {note}", file=sys.stderr)
    sys.argv = [sys.argv[0], *forwarded]
    runpy.run_module("sglang.launch_server", run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
