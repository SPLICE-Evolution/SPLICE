"""Explicit hardware and optimizer settings, separate from method algorithms."""

from __future__ import annotations

from dataclasses import dataclass, fields
from ipaddress import IPv4Address, IPv4Network
from urllib.parse import urlsplit

from . import SLIME_REVISION
from .model_config import argument_value, model_arguments, uses_qwen35_moe


def private_weight_host(value):
    """Cross-node transport is opt-in and confined to private job IPv4 networks."""
    if not isinstance(value, str):
        return False
    try:
        address = IPv4Address(value)
    except (ValueError, TypeError):
        return False
    return any(
        address in IPv4Network(network)
        for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    )


@dataclass(frozen=True, slots=True)
class SlimeConfig:
    python: str
    model_path: str
    tokenizer_revision: str
    cuda_devices: tuple[int, ...]
    model_args: tuple[str, ...] = ()
    trust_remote_code: bool = False
    tensor_parallel_size: int = 1
    context_parallel_size: int = 1
    expert_parallel_size: int = 1
    expert_tensor_parallel_size: int | None = None
    rollout_num_gpus_per_engine: int = 1
    colocate: bool = False
    resident_rollout: bool = False
    trainer_scoring: bool = False
    use_rollout_logprobs: bool = False
    rollout_engine_urls: tuple[str, ...] = ()
    weight_update_host: str | None = None
    optimizer_cpu_offload: bool = False
    optimizer_offload_fraction: float = 1.0
    overlap_cpu_optimizer_d2h_h2d: bool = False
    seed: int = 0
    learning_rate: float = 1e-6
    kl_loss_coef: float = 0.001
    rl_minibatch_size: int | None = None
    clip_ratio: float = 0.2
    advantage_centering: str = "condition"
    max_sequence_length: int = 131072
    max_tokens_per_gpu: int = 32768
    log_probs_chunk_size: int = -1
    memory_efficient_logits: bool = False
    allocator_max_split_size_mb: int | None = None
    empty_cuda_cache_at_boundaries: bool = False
    allocator_garbage_collection_threshold: float | None = None
    timeout_seconds: int = 7200
    distributed_timeout_minutes: int | None = None
    checkpoint_root: str = ""
    source_version: str = ""
    debug_anomaly: bool = False
    revision: str = SLIME_REVISION

    def __post_init__(self):
        if type(self.trust_remote_code) is not bool:
            raise ValueError("trust_remote_code must be a boolean")
        if not isinstance(self.model_args, (tuple, list)) or any(
            not isinstance(value, str) or not value for value in self.model_args
        ):
            raise ValueError(
                "model_args must be a list of Slime model argument strings"
            )
        object.__setattr__(self, "model_args", tuple(self.model_args))
        if self.advantage_centering not in {"joint", "condition"}:
            raise ValueError("advantage_centering must be joint or condition")
        if (
            type(self.optimizer_cpu_offload) is not bool
            or type(self.overlap_cpu_optimizer_d2h_h2d) is not bool
            or type(self.optimizer_offload_fraction) not in {int, float}
            or not 0 < self.optimizer_offload_fraction <= 1
            or (
                not self.optimizer_cpu_offload
                and (
                    self.optimizer_offload_fraction != 1
                    or self.overlap_cpu_optimizer_d2h_h2d
                )
            )
        ):
            raise ValueError("invalid explicit CPU optimizer offload settings")
        if not self.checkpoint_root or not self.source_version:
            raise ValueError(
                "checkpoint_root and source_version are required for durable complete saves"
            )
        if not self.cuda_devices or len(set(self.cuda_devices)) != len(
            self.cuda_devices
        ):
            raise ValueError("training requires explicit, distinct CUDA devices")
        if any(value < 0 for value in self.cuda_devices):
            raise ValueError("CUDA indices must be nonnegative")
        for value in (
            self.tensor_parallel_size,
            self.context_parallel_size,
            self.rollout_num_gpus_per_engine,
            self.learning_rate,
            self.clip_ratio,
            self.max_sequence_length,
            self.max_tokens_per_gpu,
            self.timeout_seconds,
        ):
            if value <= 0:
                raise ValueError("Slime sizes, rates, and limits must be positive")
        if len(self.cuda_devices) % (
            self.tensor_parallel_size * self.context_parallel_size
        ):
            raise ValueError(
                "GPU count must be divisible by tensor × context parallel size"
            )
        expert_tp = self.expert_tensor_parallel_size or self.tensor_parallel_size
        if (
            type(self.expert_parallel_size) is not int
            or self.expert_parallel_size < 1
            or (
                self.expert_tensor_parallel_size is not None
                and (
                    type(self.expert_tensor_parallel_size) is not int
                    or self.expert_tensor_parallel_size < 1
                )
            )
            or len(self.cuda_devices) % (expert_tp * self.expert_parallel_size)
        ):
            raise ValueError(
                "GPU count must be divisible by expert tensor × expert parallel size"
            )
        if self.kl_loss_coef < 0 or not self.tokenizer_revision:
            raise ValueError("invalid KL coefficient or missing tokenizer provenance")
        if self.rl_minibatch_size is not None and (
            type(self.rl_minibatch_size) is not int or self.rl_minibatch_size <= 0
        ):
            raise ValueError("rl_minibatch_size must be a positive integer")
        if (
            type(self.log_probs_chunk_size) is not int
            or self.log_probs_chunk_size == 0
            or self.log_probs_chunk_size < -1
        ):
            raise ValueError("log_probs_chunk_size must be -1 or a positive integer")
        if type(self.memory_efficient_logits) is not bool:
            raise ValueError("memory_efficient_logits must be a boolean")
        if self.memory_efficient_logits and (
            self.log_probs_chunk_size <= 0 or self.context_parallel_size != 1
        ):
            raise ValueError(
                "memory_efficient_logits requires chunked logprobs and CP1"
            )
        if self.allocator_max_split_size_mb is not None and (
            type(self.allocator_max_split_size_mb) is not int
            or self.allocator_max_split_size_mb <= 20
        ):
            raise ValueError("allocator_max_split_size_mb must be an integer > 20")
        if type(self.empty_cuda_cache_at_boundaries) is not bool:
            raise ValueError("empty_cuda_cache_at_boundaries must be a boolean")
        if self.empty_cuda_cache_at_boundaries and (
            not self.memory_efficient_logits or self.allocator_max_split_size_mb is None
        ):
            raise ValueError(
                "empty_cuda_cache_at_boundaries requires memory-efficient logits "
                "and an explicit allocator split limit"
            )
        threshold = self.allocator_garbage_collection_threshold
        if threshold is not None and (
            type(threshold) not in {int, float}
            or not 0 < threshold < 1
            or not self.empty_cuda_cache_at_boundaries
        ):
            raise ValueError(
                "allocator_garbage_collection_threshold requires a number between "
                "0 and 1 and explicit cache release boundaries"
            )
        if self.distributed_timeout_minutes is not None and (
            type(self.distributed_timeout_minutes) is not int
            or self.distributed_timeout_minutes <= 0
        ):
            raise ValueError("distributed_timeout_minutes must be a positive integer")
        if self.colocate:
            if self.cuda_devices != tuple(range(len(self.cuda_devices))):
                raise ValueError(
                    "colocation requires ordered node-local GPUs starting at 0"
                )
            rollout_gpus = (
                len(self.rollout_engine_urls) * self.rollout_num_gpus_per_engine
            )
            if self.resident_rollout and rollout_gpus < len(self.cuda_devices):
                raise ValueError(
                    "resident rollout engines must cover every training GPU"
                )
            if not self.resident_rollout and not (
                0 < rollout_gpus <= len(self.cuda_devices)
            ):
                raise ValueError(
                    "colocated rollout engines must occupy a nonempty prefix "
                    "of the training GPUs"
                )
        elif self.rollout_engine_urls and not self.resident_rollout:
            raise ValueError("explicit rollout engine pools require colocation")
        if len(set(self.rollout_engine_urls)) != len(self.rollout_engine_urls):
            raise ValueError("rollout engine URLs must be distinct")
        if self.weight_update_host is not None:
            if self.colocate or not self.resident_rollout:
                raise ValueError(
                    "a remote weight-update host requires resident separate GPUs"
                )
            if not private_weight_host(self.weight_update_host):
                raise ValueError("weight_update_host must be a private IPv4 address")
        for url in self.rollout_engine_urls:
            parsed = urlsplit(url)
            local = parsed.hostname in {"127.0.0.1", "localhost", "::1"}
            remote = self.weight_update_host is not None and private_weight_host(
                parsed.hostname
            )
            if (
                parsed.scheme != "http"
                or not (local or remote)
                or parsed.port is None
                or parsed.path
                or parsed.query
                or parsed.fragment
                or parsed.username
                or parsed.password
            ):
                raise ValueError(
                    "engines require node-local HTTP origins or an explicit private weight-update host"
                )

    @classmethod
    def from_mapping(cls, value):
        unknown = set(value) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"unsupported Slime settings: {sorted(unknown)}")
        devices = value["cuda_devices"]
        if isinstance(value.get("rollout_engine_urls"), str):
            raise ValueError("rollout engine URLs must be a list")
        if isinstance(devices, str):
            devices = tuple(int(item.strip()) for item in devices.split(","))
        return cls(
            **{
                **value,
                "cuda_devices": tuple(devices),
                "model_args": value.get("model_args", ()),
                "rollout_engine_urls": tuple(value.get("rollout_engine_urls", ())),
            }
        )


def training_batch_layout(request, config):
    """Return rollout batch, native optimizer batch, and steps for one request."""
    phase = request["phase"]
    if phase not in {"grpo", "contrastive"}:
        raise ValueError("unsupported SPLICE training phase")
    count = len(request["batch"]["rollouts"])
    configured = (
        config.get("rl_minibatch_size")
        if isinstance(config, dict)
        else config.rl_minibatch_size
    )
    if phase not in {"grpo", "contrastive"} or configured is None:
        return count, count, 1
    group_size = request["batch"]["group_size"]
    if configured % group_size:
        raise ValueError("rl_minibatch_size must preserve complete GRPO reward groups")
    if configured > count:
        if count % group_size:
            raise ValueError(
                "GRPO epoch tail must preserve complete GRPO reward groups"
            )
        return count, count, 1
    if count % configured:
        raise ValueError("GRPO rollout count must be divisible by rl_minibatch_size")
    return count, configured, count // configured


def validate_memory_efficient_request(request, *, trainer_scoring, config):
    """Use the same supported loss contract in argument and actor setup."""
    guidance = request.get("guidance", {})
    native_mixed_csd = (
        request["phase"] == "contrastive"
        and trainer_scoring
        and guidance.get("mode") == "mixed_grpo_bare_csd"
        and guidance.get("config", {}).get("refresh_each_minibatch") is True
    )
    if not uses_qwen35_moe(config) or not (
        request["phase"] == "grpo" or native_mixed_csd
    ):
        raise ValueError(
            "memory_efficient_logits is supported only for Qwen35 MoE GRPO "
            "or refreshed native mixed CSD"
        )


def training_arguments(request, config):
    parent = request["parent"]
    args = model_arguments(config)
    num_experts = int(argument_value(args, "--num-experts", 0))
    model_arg_count = len(args)
    if config.memory_efficient_logits:
        validate_memory_efficient_request(
            request, trainer_scoring=config.trainer_scoring, config=config
        )
    count, global_batch_size, optimizer_steps = training_batch_layout(request, config)
    if num_experts:
        if num_experts % config.expert_parallel_size:
            raise ValueError("expert parallel size must divide the model expert count")
        args.extend(
            [
                "--expert-model-parallel-size",
                str(config.expert_parallel_size),
                "--expert-tensor-parallel-size",
                str(config.expert_tensor_parallel_size or config.tensor_parallel_size),
            ]
        )
        if config.tensor_parallel_size > 1 and "--sequence-parallel" not in args:
            args.append("--sequence-parallel")
    elif (
        config.expert_parallel_size != 1
        or config.expert_tensor_parallel_size is not None
    ):
        raise ValueError("expert parallel settings require a supported MoE model")
    settings = {
        "hf-checkpoint": config.model_path,
        "load": parent["training_path"],
        "ref-load": parent["reference_path"],
        "save": request["training_path"],
        "save-hf": request["inference_path"],
        "save-interval": 1,
        "actor-num-nodes": 1,
        "actor-num-gpus-per-node": len(config.cuda_devices),
        "rollout-num-gpus-per-engine": config.rollout_num_gpus_per_engine,
        "tensor-model-parallel-size": config.tensor_parallel_size,
        "context-parallel-size": config.context_parallel_size,
        "rollout-batch-size": count,
        "n-samples-per-prompt": 1,
        "global-batch-size": global_batch_size,
        "num-steps-per-rollout": optimizer_steps,
        "micro-batch-size": 1,
        "start-rollout-id": request["rollout_id"],
        "num-rollout": request["rollout_id"] + 1,
        "seq-length": config.max_sequence_length,
        "max-tokens-per-gpu": config.max_tokens_per_gpu,
        # Split vocabulary log-prob computation along the token dimension;
        # this preserves sequence lengths and the complete-vocabulary loss.
        "log-probs-chunk-size": config.log_probs_chunk_size,
        "rollout-max-response-len": config.max_sequence_length,
        "seed": config.seed,
        "lr": config.learning_rate,
        "lr-decay-style": "constant",
        "weight-decay": 0.0,
        "optimizer": "adam",
        "adam-beta1": 0.9,
        "adam-beta2": 0.95,
        "clip-grad": 1.0,
        "rollout-temperature": 1.0,
        # Slime owns no generation here. In the pinned trainer these flags
        # select the probability measure used by both policy and reference
        # forwards; top_p != 1 enables truncated-support replay. Captured old
        # logprobs use the complete vocabulary, so the trainer must too.
        # Actual external generation keeps its independently configured
        # temperature=1, top_p=0.95, top_k=20 in CapturingPolicyClient.
        "rollout-top-p": 1.0,
        "rollout-top-k": -1,
        "attention-dropout": 0.0,
        "hidden-dropout": 0.0,
        "attention-backend": "flash",
        "recompute-granularity": "full",
        "recompute-method": "uniform",
        "recompute-num-layers": 1,
        "data-source-path": "splice.runtime.training.slime.bridge.FrozenDataSource",
        "rollout-function-path": "splice.runtime.training.slime.bridge.generate_rollout",
        "custom-reward-post-process-path": "splice.runtime.training.slime.bridge.post_process_rewards",
    }
    # Slow first-use compilation can exceed the native collective timeout.
    # Leave its default unchanged unless the run explicitly supplies a limit.
    if config.distributed_timeout_minutes is not None:
        settings["distributed-timeout-minutes"] = config.distributed_timeout_minutes
    for key, value in settings.items():
        args.extend([f"--{key}", str(value)])
    args.extend(
        [
            "--debug-train-only",
            "--bf16",
            "--use-distributed-optimizer",
            "--use-dynamic-batch-size",
            # Each worker sizes a one-update horizon. Restore the constant
            # scheduler and its consumed-sample counter from the native parent
            # instead of comparing that horizon to the previous worker's.
            "--use-checkpoint-opt-param-scheduler",
        ]
    )
    if config.optimizer_cpu_offload:
        args.extend(
            [
                "--optimizer-cpu-offload",
                "--optimizer-offload-fraction",
                str(config.optimizer_offload_fraction),
                "--use-precision-aware-optimizer",
            ]
        )
        if config.overlap_cpu_optimizer_d2h_h2d:
            args.append("--overlap-cpu-optimizer-d2h-h2d")
    if config.colocate:
        if not request.get("persistent"):
            raise ValueError("colocation requires a persistent training session")
        args.extend(["--colocate", "--offload-train", "--offload-rollout"])
    if request["phase"] == "contrastive":
        guidance = request.get("guidance", {})
        if guidance.get("config", {}).get(
            "joint_logprob_threshold"
        ) is not None and not (
            config.trainer_scoring
            and guidance["mode"] == "mixed_grpo_bare_csd"
            and guidance["config"].get("refresh_each_minibatch")
        ):
            raise ValueError("CSD probability masking requires current native teachers")
        args.extend(
            [
                "--loss-type",
                "custom_loss",
                "--custom-loss-function-path",
                "splice.runtime.training.slime.contrastive.loss",
            ]
        )
        if config.trainer_scoring:
            args.extend(
                [
                    "--rollout-data-postprocess-path",
                    "splice.runtime.training.slime.trainer_guidance.prepare_batch",
                    "--custom-megatron-before-train-step-hook-path",
                    "splice.runtime.training.slime.trainer_guidance.before_step",
                ]
            )
    args.extend(
        [
            "--advantage-estimator",
            "grpo",
            "--eps-clip",
            str(config.clip_ratio),
            "--eps-clip-high",
            str(config.clip_ratio),
        ]
    )
    if config.use_rollout_logprobs:
        args.append("--use-rollout-logprobs")
    if config.kl_loss_coef:
        args.extend(
            [
                "--use-kl-loss",
                "--kl-loss-coef",
                str(config.kl_loss_coef),
                "--kl-loss-type",
                "low_var_kl",
            ]
        )
    if config.model_args:
        managed = {
            value.split("=", 1)[0]
            for value in args[model_arg_count:]
            if value.startswith("--")
        }
        forbidden = {
            "--no-save-optim",
            "--no-save-rng",
            "--no-load-optim",
            "--no-load-rng",
            "--finetune",
            "--entropy-coef",
            "--custom-advantage-function-path",
            "--custom-tis-function-path",
            "--custom-pg-loss-reducer-function-path",
            "--disable-compute-advantages-and-returns",
            "--normalize-advantages",
            "--disable-grpo-std-normalization",
            "--disable-rewards-normalization",
            "--use-unbiased-kl",
            "--use-tis",
            "--kl-coef",
            "--eps-clip-c",
            "--ref-update-interval",
            "--reset-optimizer-states",
            "--use-stateless-adam",
            "--loss-type",
            "--custom-loss-function-path",
            "--custom-megatron-before-train-step-hook-path",
            "--use-kl-loss",
            "--kl-loss-coef",
            "--kl-loss-type",
            "--pipeline-model-parallel-size",
            "--mtp-num-layers",
        }
        for value in config.model_args:
            if not value.startswith("--"):
                continue
            flag = value.split("=", 1)[0]
            if flag in managed | forbidden or flag.startswith(
                (
                    "--rollout-",
                    "--save-",
                    "--load-",
                    "--debug-",
                    "--offload-",
                    "--no-load-",
                    "--no-save-",
                )
            ):
                raise ValueError(
                    f"training.model_args cannot override protocol option {flag}"
                )
    return args
