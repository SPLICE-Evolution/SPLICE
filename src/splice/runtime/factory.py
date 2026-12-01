"""Connect SPLICE to a benchmark and independently configured model roles."""

from dataclasses import dataclass
from pathlib import Path

from ..artifacts import ArtifactStore
from ..benchmarks.registry import import_component, load_benchmark_from_config
from ..core.models import ModelState
from ..methods.splice import Splice, SpliceUpdater
from ..methods.splice.editor import SkillDocFileEditor
from .distillation import RawEvidenceStructuredJSONClient
from .inference import OpenAICompatibleClient, OpenAICompatibleConfig
from .inference.audit import AuditedClient


@dataclass
class RunComposition:
    benchmark: object
    method: object
    initial_state: object
    training_session: object = None
    teacher_benchmark: object = None


def build_composition(*, resolved, run_root: Path, evaluation_only=False):
    def client(config, role):
        if config is None:
            return None
        native = OpenAICompatibleClient(
            OpenAICompatibleConfig.from_mapping(config), allow_budget_reduction=False
        )
        return (
            AuditedClient(native, run_root / "debug" / role)
            if resolved.debug_requests
            else native
        )

    inference = client(resolved.model, "task")
    optimizer = (
        client(resolved.optimizer_model, "optimizer") if not evaluation_only else None
    )
    if resolved.protocol_name != "splice_joint_evolution":
        from .training.factory import build_policy_components

        benchmark, method, initial, session, teacher = build_policy_components(
            resolved=resolved,
            run_root=run_root,
            inference=inference,
            optimizer_inference=optimizer,
            structured_builder=_build_distillation_client,
            benchmark_builder=_build_benchmark,
            evaluation_only=evaluation_only,
        )
        return RunComposition(benchmark, method, initial, session, teacher)
    benchmark = _build_benchmark(
        config=resolved.benchmark, inference=inference, run_root=run_root
    )
    updater = None
    if not evaluation_only:
        store = ArtifactStore(run_root)
        updater = SpliceUpdater(
            _build_distillation_client(
                method_config=resolved.method,
                model_config=resolved.optimizer_model,
                native_inference=optimizer,
                run_root=run_root,
            ),
            store=store,
            generation_guidance=benchmark.knowledge_generation_guidance(),
            editor=SkillDocFileEditor(
                optimizer,
                store=store,
                max_output_tokens=resolved.method["evolution"]["max_output_tokens"],
                debug=resolved.debug_requests,
                **resolved.method["editor"],
            ),
            **resolved.method["evolution"],
        )
    method = Splice(updater=updater)
    model = ModelState(
        version=resolved.model["model_id"], metadata={"backend": "openai_compatible"}
    )
    return RunComposition(benchmark, method, method.initialize(model))


def _build_distillation_client(
    *, method_config, model_config, native_inference, run_root
):
    return RawEvidenceStructuredJSONClient(
        native_inference, strict_output=True, **method_config["distiller"]
    )


def _build_benchmark(*, config, inference, run_root):
    adapter = config.get("adapter", config["name"])
    name = adapter.casefold()
    factory = config.get("executor_factory")
    if factory is not None:
        executor = import_component(factory)(
            config=config, inference=inference, run_root=Path(run_root)
        )
        if not callable(getattr(executor, "execute", None)):
            raise TypeError("benchmark.executor_factory must return an EpisodeExecutor")
    elif name == "livemathematicianbench":
        from ..benchmarks.livemathematicianbench.executor import (
            LiveMathematicianBenchExecutor,
        )

        executor = LiveMathematicianBenchExecutor(
            client=inference, max_completion_tokens=config["max_completion_tokens"]
        )
    elif name == "spreadsheetbench":
        from ..benchmarks.execution import ContainerConfig
        from ..benchmarks.spreadsheetbench.executor import SpreadsheetExecutor

        executor = SpreadsheetExecutor(
            client=inference,
            max_turns=config["max_turns"],
            max_completion_tokens=config["max_completion_tokens"],
            execution_timeout=config["execution_timeout_seconds"],
            container=ContainerConfig(**config.get("execution", {})),
        )
    elif name == "livecodebench":
        from ..benchmarks.execution import ContainerConfig
        from ..benchmarks.livecodebench.executor import LiveCodeBenchExecutor

        executor = LiveCodeBenchExecutor(
            data_root=Path(config["data_root"]),
            evaluator_root=Path(config["official_evaluator_root"]),
            client=inference,
            max_completion_tokens=config["max_completion_tokens"],
            test_timeout_seconds=config["test_timeout_seconds"],
            evaluator_timeout_seconds=config["evaluator_timeout_seconds"],
            container=ContainerConfig(**config.get("execution", {})),
        )
    elif name == "webshop":
        from ..benchmarks.webshop.executor import (
            OpenAIWebShopPolicy,
            WebShopGymExecutor,
            official_environment_factory,
        )

        executor = WebShopGymExecutor(
            environment_factory=official_environment_factory(
                human_goals=config["human_goals"],
                num_products=config["num_products"],
                catalog_seed=config["catalog_seed"],
                expected_goal_count=config["official_task_count"],
            ),
            policy=OpenAIWebShopPolicy(
                client=inference,
                history_turns=config["history_turns"],
                max_output_tokens=config["max_output_tokens_per_action"],
            ),
            max_steps=config["max_steps"],
        )
    else:
        # A custom Benchmark can own execution, or receive a configured executor.
        executor = None
    return load_benchmark_from_config(config, executor=executor)
