"""Give native NCCL weight transport a private peer address while Ray stays local."""

from types import FunctionType, MethodType, SimpleNamespace

from .config import private_weight_host


def _with_globals(function, changes):
    result = FunctionType(
        function.__code__,
        {**function.__globals__, **changes},
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def bind_weight_update_host(updater, address):
    """Adapt the pinned native connector without mutating Slime or Ray globals.

    Slime normally advertises Ray's node address to the inference engines. Our
    trainer's Ray control plane deliberately listens on loopback. Only the
    independent NCCL rendezvous needs the pod's private, peer-reachable address.
    Keep Slime's group ranks, tensor transport and update implementation intact.
    """
    if not private_weight_host(address):
        raise ValueError("weight transport requires a private IPv4 address")
    original = updater.connect_rollout_engines.__func__
    name = "connect_rollout_engines_from_distributed"
    connector = original.__globals__.get(name)
    if not callable(connector) or "ray" not in connector.__globals__:
        raise RuntimeError("native weight connector differs from the pinned interface")
    ray = connector.__globals__["ray"]

    class LocalRay:
        _private = SimpleNamespace(
            services=SimpleNamespace(get_node_ip_address=lambda: address)
        )

        def __getattr__(self, name):
            return getattr(ray, name)

    connect = _with_globals(connector, {"ray": LocalRay()})
    method = _with_globals(original, {name: connect})
    updater.connect_rollout_engines = MethodType(method, updater)
