"""The public package exposes SPLICE only."""

from .splice.method import Splice

POLICY_METHODS = frozenset()
OPTIMIZER_METHODS = frozenset({"splice"})


def method_names():
    return ("splice",)


def method_class(name):
    if name != "splice":
        raise ValueError(f"unsupported method: {name}")
    return Splice
