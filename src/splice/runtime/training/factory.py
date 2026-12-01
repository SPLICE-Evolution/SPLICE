"""Compose policy methods without importing GPU libraries in ordinary runs."""

from __future__ import annotations

from dataclasses import replace

from ...artifacts import ArtifactStore
from ...core.models import ModelState
from ..inference import OpenAICompatibleConfig
from .capture import TokenGenerationClient
from .records import PolicyCheckpoint
from .slime import SLIME_REVISION
from .slime.config import SlimeConfig
from .slime.engine_pool import SGLangEnginePool
from .slime.identity import ensure_run_identity
from .slime.persistent import PersistentSlimeSession
from .slime.session import SGLangWeights


class EvaluationSession:
    def __init__(self, weights):
        self.weights = weights

    def activate(self, checkpoint):
        self.weights.activate(checkpoint)

    def close(self):
        pass


def build_policy_components(
    *,
    resolved,
    run_root,
    inference,
    optimizer_inference,
    structured_builder,
    benchmark_builder,
    evaluation_only,
):
    store = ArtifactStore(run_root)
    config = resolved.method
    name = config["name"]
    if name != "splice":
        raise ValueError("training supports SPLICE only")
    model_config = resolved.model
    serving = OpenAICompatibleConfig.from_mapping(model_config)
    weights = SGLangWeights(serving)
    teacher = None
    if evaluation_only:
        session = EvaluationSession(weights)
        model = ModelState(version=model_config["model_id"])
    else:
        from transformers import AutoTokenizer

        training = dict(resolved.training)
        sampling = training.pop("rollout_sampling")
        training.setdefault("seed", resolved.protocol_options.student_seed)
        training = SlimeConfig.from_mapping(training)
        if (
            resolved.protocol_name == "splice_async_training"
            and not training.resident_rollout
        ):
            raise ValueError("asynchronous training requires resident_rollout")
        if training.context_parallel_size != 1:
            raise ValueError("SPLICE contrastive training requires CP=1")
        if training.colocate or training.resident_rollout:
            if resolved.protocol_options.checkpoint_retention not in {
                "live",
                "final",
                "epoch",
                "recovery",
            }:
                raise ValueError("colocation requires persistent checkpoint retention")
            pool_type = SGLangEnginePool
            pool_options = {}
            if training.resident_rollout:
                from .slime.resident_pool import ResidentSGLangEnginePool

                pool_type = ResidentSGLangEnginePool
                pool_options["shared_engine_count"] = (
                    len(training.cuda_devices) // training.rollout_num_gpus_per_engine
                    if training.colocate
                    else 0
                )
            weights = pool_type(
                serving,
                training.rollout_engine_urls,
                max_requests_per_engine=resolved.serving["max_running_requests"],
                **pool_options,
            )
        transport = weights.generate if training.rollout_engine_urls else None
        if training.resident_rollout:
            from ...core.rollouts import current_attempt

            def transport(payload):
                generate = (
                    weights.generate
                    if current_attempt().context.metadata.get("rollout_role")
                    == "policy"
                    else weights.generate_evaluation
                )
                return generate(payload)

        tokenizer = AutoTokenizer.from_pretrained(
            training.model_path,
            local_files_only=True,
            trust_remote_code=training.trust_remote_code,
        )
        model_id = model_config["model_id"]
        checkpoint = PolicyCheckpoint(
            "policy-initial",
            model_id,
            training.model_path,
            training.model_path,
            training.model_path,
            0,
            SLIME_REVISION,
        )
        ref = store.ensure_json("training/policies/policy-initial.json", checkpoint)
        model = ModelState(
            checkpoint.policy_version,
            ref,
            {"base_model_id": model_id, "optimizer_step": 0, "backend": "slime"},
        )
        capture = TokenGenerationClient(
            config=replace(serving, **sampling),
            tokenizer=tokenizer,
            tokenizer_revision=training.tokenizer_revision,
            policy_version=checkpoint.policy_version,
            store=store,
            evaluation_config=serving,
            strict_budget=True,
            transport=transport,
        )
        session_options = dict(
            config=training,
            store=store,
            capture_client=capture,
            weights=weights,
        )
        session = PersistentSlimeSession(
            max_updates=resolved.protocol_options.training_batch_upper_bound(
                resolved.benchmark["split_counts"]["train"]
            ),
            **session_options,
        )
        from ...core.serialization import to_primitive

        def public_settings(value):
            if isinstance(value, dict):
                return {
                    k: public_settings(v)
                    for k, v in value.items()
                    if k not in {"api_key", "token", "password"}
                }
            if isinstance(value, (tuple, list)):
                return [public_settings(v) for v in value]
            return value

        identity = {
            "run_id": getattr(resolved, "run_id", None) or run_root.name,
            "training_seed": resolved.protocol_options.student_seed,
            "source_version": training.source_version,
            "configuration": public_settings(
                to_primitive(
                    {
                        "benchmark": resolved.benchmark,
                        "method": resolved.method,
                        "model": resolved.model,
                        "optimizer_model": resolved.optimizer_model,
                        "protocol": resolved.protocol_options,
                        "training": training,
                        "protocol_name": resolved.protocol_name,
                    }
                )
            ),
        }
        ensure_run_identity(store, identity)
        inference = capture
    benchmark = benchmark_builder(
        config=resolved.benchmark, inference=inference, run_root=run_root
    )
    structured = None
    if not evaluation_only:
        structured = structured_builder(
            method_config=config,
            model_config=resolved.optimizer_model,
            native_inference=optimizer_inference,
            run_root=run_root,
        )
    from ...methods.splice import SpliceUpdater
    from ...methods.splice.editor import SkillDocFileEditor
    from ...methods.splice.training import TrainableSplice
    from .teachers import KnowledgeTeachers

    updater = None
    if not evaluation_only:
        editor = SkillDocFileEditor(
            optimizer_inference,
            store=store,
            max_output_tokens=config["evolution"]["max_output_tokens"],
            debug=resolved.debug_requests,
            **config["editor"],
        )
        updater = SpliceUpdater(
            structured,
            store=store,
            editor=editor,
            generation_guidance=benchmark.knowledge_generation_guidance(),
            **config["evolution"],
        )
    method = TrainableSplice(
        updater=updater,
        session=session,
        store=store,
        teachers=KnowledgeTeachers(
            capture=capture,
            store=store,
            workers=resolved.max_concurrency,
            rollout_with_skill=resolved.protocol_options.rollout_with_skill,
        )
        if not evaluation_only
        else None,
    )
    if not evaluation_only and training.resident_rollout:
        draft = TokenGenerationClient(
            config=capture.config,
            tokenizer=tokenizer,
            tokenizer_revision=training.tokenizer_revision,
            policy_version="background-draft",
            store=store,
            transport=weights.generate_draft,
            capture_prefix="background/capture",
            evaluation_config=serving,
            strict_budget=True,
            draft=True,
        )
        method.background_benchmark = benchmark_builder(
            config=resolved.benchmark,
            inference=draft,
            run_root=run_root / "background/benchmark",
        )
    return benchmark, method, method.initialize(model), session, teacher
