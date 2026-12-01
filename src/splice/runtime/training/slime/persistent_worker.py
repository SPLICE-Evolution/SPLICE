"""A private Ray trainer that consumes commands until coordinator EOF."""

from __future__ import annotations

import json
import math
import os
import signal
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from .worker_failure import command_failure, report_active_failure


def aggregate_optimizer_metrics(rows):
    """Summarize one outer policy cycle without hiding its native updates."""
    if not rows:
        raise ValueError("optimizer metrics are empty")
    if any(not row for row in rows):
        raise ValueError("optimizer metric rows must be nonempty")
    keys = set(rows[0])
    if any(set(row) != keys for row in rows):
        raise ValueError("optimizer metric rows use inconsistent fields")
    result = {}
    for key in sorted(keys):
        values = [float(row[key]) for row in rows]
        if any(not math.isfinite(value) for value in values):
            raise ValueError("optimizer metrics must be finite")
        result[key] = values[-1] if key == "train/step" else sum(values) / len(values)
    result["train/native_optimizer_steps"] = float(len(rows))
    return result


def release_rollout_object_refs(data, free_refs=None):
    """Release completed DP rollout shards from Ray's object store."""
    refs = [item.inner for item in data]
    if not refs:
        return 0
    if free_refs is None:
        from ray._private.internal_api import free as free_refs

    free_refs(refs, local_only=False)
    return len(refs)


class ExternalSGLangEngine:
    """Adapt Slime's distributed weight transport to the operator-owned server."""

    def __init__(self, url, timeout):
        from types import SimpleNamespace

        from .session import SGLangWeights

        self.http = SGLangWeights(
            SimpleNamespace(
                base_url=url,
                timeout_seconds=timeout,
                api_key=os.environ["SPLICE_ROLLOUT_API_KEY"],
            )
        )
        self.policy_version = None

    def _request(self, route, payload=None):
        response = self.http._request(route, payload)
        if isinstance(response, dict) and response.get("success") is False:
            raise RuntimeError(f"SGLang rejected {route}")
        return response

    def set_policy_version(self, version):
        self.policy_version = version

    def init_weights_update_group(self, **payload):
        return self._request("init_weights_update_group", payload)

    def destroy_weights_update_group(self, group_name):
        return self._request("destroy_weights_update_group", {"group_name": group_name})

    def pause_generation(self):
        return self._request("pause_generation", {})

    def continue_generation(self):
        return self._request("continue_generation", {})

    def flush_cache(self):
        # SGLang 0.5.9 returns plain text here; HTTP status acknowledges success.
        return self.http._request("flush_cache", text_response=True)

    def release_memory_occupation(self):
        return self._request("release_memory_occupation", {})

    def resume_memory_occupation(self, tags):
        return self._request("resume_memory_occupation", {"tags": tags})

    def validate_colocation(self, gpu_offset, gpu_count, context, model_path):
        info = self._request("server_info")
        expected = {
            "enable_memory_saver": True,
            # Native Slime updates only trained text tensors. Preserve frozen
            # vision/MTP tensors too, and preserve weights across a save-only
            # sleep/wake cycle that performs no policy update.
            "enable_weights_cpu_backup": True,
            "tp_size": gpu_count,
            "pp_size": 1,
            "dp_size": 1,
            "base_gpu_id": gpu_offset,
            "context_length": context,
            "model_path": model_path,
            "enable_deterministic_inference": False,
            "sampling_backend": "flashinfer",
        }
        mismatches = [key for key, value in expected.items() if info.get(key) != value]
        if mismatches:
            raise RuntimeError(
                "SGLang server does not match the colocated GPU layout: "
                + ", ".join(mismatches)
            )
        return expected

    def update_weights_from_tensor(
        self,
        *,
        serialized_named_tensors,
        load_format=None,
        flush_cache=False,
        weight_version=None,
    ):
        if self.policy_version is None:
            raise RuntimeError("weight synchronization requires a policy identity")
        return self._request(
            "update_weights_from_tensor",
            {
                "serialized_named_tensors": serialized_named_tensors,
                "load_format": load_format,
                "flush_cache": flush_cache,
                "weight_version": self.policy_version,
            },
        )

    def update_weights_from_distributed(
        self, *, names, dtypes, shapes, group_name, weight_version, load_format=None
    ):
        if self.policy_version is None:
            raise RuntimeError("weight synchronization requires a policy identity")
        return self._request(
            "update_weights_from_distributed",
            {
                "names": names,
                "dtypes": [str(dtype).removeprefix("torch.") for dtype in dtypes],
                "shapes": [list(shape) for shape in shapes],
                "group_name": group_name,
                "weight_version": self.policy_version,
                "load_format": load_format,
                "flush_cache": False,
            },
        )

    def verify(self, version):
        if self._request("get_weight_version").get("weight_version") != version:
            raise RuntimeError("SGLang did not acknowledge the synchronized policy")


class EngineLock:
    def __init__(self):
        self.locked = False

    def acquire(self):
        if self.locked:
            return False
        self.locked = True
        return True

    def release(self):
        self.locked = False


@contextmanager
def checkpoint_destination(actor_args, megatron_args, request):
    """Temporarily point both Slime and Megatron at one immutable save location."""
    objects = {id(args): args for args in (actor_args, megatron_args)}
    previous = [(args, args.save, args.save_hf) for args in objects.values()]
    try:
        for args in objects.values():
            args.save = request["training_path"]
            args.save_hf = request["inference_path"]
        yield
    finally:
        for args, save, save_hf in previous:
            args.save, args.save_hf = save, save_hf


def persistent_actor(debug_anomaly=False):
    from .worker import reporting_actor

    class Actor(reporting_actor(debug_anomaly)):
        def init(self, *args, **kwargs):
            self.loaded_next_rollout = super().init(*args, **kwargs)
            return self.loaded_next_rollout

        def recovery_state(self):
            optimizers = getattr(self.optimizer, "chained_optimizers", [self.optimizer])
            return {
                "loaded_next_rollout": self.loaded_next_rollout,
                "scheduler_samples": int(self.opt_param_scheduler.num_steps),
                "optimizer_state_entries": [
                    len(optimizer.state) for optimizer in optimizers
                ],
                "no_load_optim": bool(self.args.no_load_optim),
                "no_load_rng": bool(self.args.no_load_rng),
                "no_save_optim": bool(self.args.no_save_optim),
                "no_save_rng": bool(self.args.no_save_rng),
            }

        def resume_state(self):
            return self.recovery_state()

        def train(self, *args, **kwargs):
            try:
                rows = super().train(*args, **kwargs)
            except BaseException as error:
                report_active_failure(error)
                raise
            for row in rows:
                row["runtime/trainer_pid"] = float(os.getpid())
                row["runtime/scheduler_samples"] = float(
                    self.opt_param_scheduler.num_steps
                )
            return rows

        def prepare_update(self, request):
            from .config import training_batch_layout

            phase = request["phase"]
            if phase not in {"grpo", "contrastive"}:
                raise ValueError("unsupported training phase")
            rollout_batch, global_batch, optimizer_steps = training_batch_layout(
                request, request["config"]
            )
            args = self.args
            args.rollout_batch_size = rollout_batch
            args.global_batch_size = global_batch
            args.num_steps_per_rollout = optimizer_steps
            args.loss_type = {
                "grpo": "policy_loss",
                "contrastive": "custom_loss",
            }[phase]
            args.calculate_per_token_loss = False
            args.compute_advantages_and_returns = True
            args.use_kl_loss = request["config"]["kl_loss_coef"] > 0
            if phase == "contrastive":
                from .contrastive import frozen_request

                # Each actor refreshes at the request boundary. Dynamic CSD
                # supplies one native minibatch per request; its microbatches
                # all share the same scores and original behavior denominator.
                frozen_request.cache_clear()
                if frozen_request()["update_id"] != request["update_id"]:
                    raise RuntimeError("contrastive actor loaded a stale request")
            rate = request["config"]["learning_rate"]
            args.lr = self.opt_param_scheduler.max_lr = rate
            self.opt_param_scheduler.step(increment=0)

        @contextmanager
        def transfer_context(self):
            if not self.args.offload_train:
                yield
                return
            from slime.utils.reloadable_process_group import (
                destroy_process_groups,
                reload_process_groups,
            )
            from torch_memory_saver import torch_memory_saver

            reload_process_groups()
            try:
                # Match pinned Slime's update_weights(): do not wake the full
                # trainer while inference weights occupy the same GPUs.
                with torch_memory_saver.disable():
                    yield
            finally:
                destroy_process_groups()

        def connect_engines(self, engines, lock, gpu_count, weight_update_host=None):
            if weight_update_host is not None:
                from .weight_transport import bind_weight_update_host

                bind_weight_update_host(self.weight_updater, weight_update_host)
            self.rollout_connections = (engines, lock, gpu_count)
            with self.transfer_context():
                self.weight_updater.connect_rollout_engines(
                    engines, lock, engine_gpu_counts=[gpu_count] * len(engines)
                )
                self.disconnect_hybrid_group()

        def synchronize_policy(self):
            # debug_train_only suppresses Slime-owned rollout servers, but the
            # existing updater can still transfer to our explicit external engine.
            with self.transfer_context():
                if self.args.colocate and self.weight_updater.use_distribute:
                    engines, lock, gpu_count = self.rollout_connections
                    self.weight_updater.connect_rollout_engines(
                        engines, lock, engine_gpu_counts=[gpu_count] * len(engines)
                    )
                try:
                    self.weight_updater.update_weights()
                finally:
                    self.disconnect_hybrid_group()

        def disconnect_engine(self):
            # The colocated updater holds IPC groups owned by the Ray process;
            # it has no distributed engine group to disconnect.
            if not self.args.colocate:
                self.weight_updater.disconnect_rollout_engines()
            else:
                self.disconnect_hybrid_group()

        def disconnect_hybrid_group(self):
            # Slime's offload destroys WORLD and all registered NCCL groups.
            # Close this extra engine group while WORLD is still alive and
            # recreate it at publication; never retain a destroyed group handle.
            updater = self.weight_updater
            if (
                self.args.colocate
                and updater.use_distribute
                and updater._is_distributed_src_rank
                and updater._model_update_groups is not None
            ):
                from slime.backends.megatron_utils.update_weight.update_weight_from_distributed import (
                    disconnect_rollout_engines_from_distributed,
                )

                disconnect_rollout_engines_from_distributed(
                    updater._group_name,
                    updater._model_update_groups,
                    updater.distributed_rollout_engines,
                )
                updater._model_update_groups = None

        def save_checkpoint_to(self, request):
            from megatron.training.global_vars import get_args

            if self.args.no_save_optim or self.args.no_save_rng:
                raise RuntimeError(
                    "complete checkpoints require optimizer and RNG saves"
                )
            with checkpoint_destination(self.args, get_args(), request):
                self.save_model(request["rollout_id"], force_sync=True)

    return Actor


def run_commands(paths, trainer):
    """Strict update/save ordering, testable independently of GPU dependencies."""
    from ....artifacts import ArtifactStore

    session_id = None
    policy_version = None
    next_rollout = 0
    saved = False
    snapshots = set()
    for path in paths:
        path = Path(path)
        with command_failure(path):
            request = json.loads(path.read_text())
            if session_id is None:
                session_id = request["session_id"]
                resumed = request.get("resume_from")
                if resumed is not None:
                    if (
                        request["operation"] != "update"
                        or request["parent"] != resumed["checkpoint"]
                        or request["rollout_id"] != resumed["completed_updates"]
                        or resumed["completed_updates"] < 1
                        or request["parent"]["optimizer_step"] < 1
                        or request["parent"]["policy_version"]
                        != resumed["live_policy"]["policy_version"]
                    ):
                        raise RuntimeError(
                            "invalid restored checkpoint or batch cursor"
                        )
                    next_rollout = resumed["completed_updates"]
                    policy_version = request["parent"]["policy_version"]
            if request["session_id"] != session_id or saved:
                raise RuntimeError(
                    "command does not belong to the active unsaved session"
                )
            if request["operation"] == "update":
                if request["rollout_id"] != next_rollout:
                    raise RuntimeError("update is out of order")
                if (
                    policy_version is not None
                    and request["parent"]["policy_version"] != policy_version
                ):
                    raise RuntimeError(
                        "update parent differs from the current live policy"
                    )
                metrics = trainer.update(request)
                if not metrics or any(not math.isfinite(v) for v in metrics.values()):
                    raise RuntimeError("expected finite native optimizer metrics")
                optimizer_steps = int(metrics.get("train/native_optimizer_steps", 1))
                if optimizer_steps <= 0:
                    raise RuntimeError("native optimizer step count must be positive")
                policy_version = request["update_id"]
                next_rollout += 1
                receipt = {
                    "optimizer_steps": optimizer_steps,
                    "metrics": metrics,
                    "policy_version": policy_version,
                    "session_id": session_id,
                }
                if "config" in request:
                    control = Path(os.environ["SPLICE_TRAIN_REQUEST"])
                    native = ArtifactStore(control.parent).read_json(
                        "native_optimizer_metrics.json"
                    )
                    ArtifactStore(path.parent).ensure_json(
                        "native_optimizer_metrics.json", native
                    )
                    if request.get("guidance", {}).get("refresh_each_minibatch"):
                        refreshed = ArtifactStore(control.parent).read_json(
                            "refreshed_guidance.json"
                        )
                        ArtifactStore(path.parent).ensure_json(
                            "refreshed_guidance.json", refreshed
                        )
            elif request["operation"] == "publish":
                trainer.publish(request["policy_version"])
                receipt = {
                    "published": True,
                    "policy_version": policy_version,
                    "session_id": session_id,
                }
            elif request["operation"] in {"save", "snapshot"}:
                if (
                    policy_version is None
                    or request["policy_version"] != policy_version
                    or request["rollout_id"] != next_rollout - 1
                ):
                    raise RuntimeError("save does not refer to the current live policy")
                if request["operation"] == "snapshot" and policy_version in snapshots:
                    raise RuntimeError("the current policy was already snapshotted")
                trainer.save(request)
                if request["operation"] == "save":
                    saved = True
                else:
                    snapshots.add(policy_version)
                receipt = {
                    "saved": True,
                    "policy_version": policy_version,
                    "session_id": session_id,
                }
            else:
                raise ValueError("unknown persistent worker command")
            ArtifactStore(path.parent).ensure_json("receipt.json", receipt)


class Trainer:
    def __init__(self):
        self.ray = None
        self.actor = None
        self.manager = None
        self.engines = []
        self.memory = None
        self.resident_rollout = False
        self.shared_engine_count = 0

    def _engines(self, method, *args):
        return self.ray.get(
            [getattr(engine, method).remote(*args) for engine in self.engines]
        )

    def _shared_engines(self, method, *args):
        return self.ray.get(
            [
                getattr(engine, method).remote(*args)
                for engine in self.engines[: self.shared_engine_count]
            ]
        )

    def _resident_engines(self, method, *args):
        return self.ray.get(
            [
                getattr(engine, method).remote(*args)
                for engine in self.engines[self.shared_engine_count :]
            ]
        )

    def _actors(self, method, *args):
        return self.ray.get(
            [
                getattr(actor, method).remote(*args)
                for actor in self.actor._actor_handlers
            ]
        )

    def start(self, request):
        import ray
        from slime.observability import logging_utils
        from slime.ray.placement_group import (
            create_placement_groups,
            create_rollout_manager,
            create_training_models,
        )
        from slime.utils.arguments import parse_args

        self.ray = ray
        sys.argv = [sys.argv[0], *request["argv"]]

        model_parser = None

        def capture_model_parser(parser):
            nonlocal model_parser
            parser.allow_abbrev = False
            model_parser = parser
            return parser

        args = parse_args(
            add_custom_arguments=capture_model_parser
            if request["config"].get("model_args")
            else None
        )
        if model_parser is not None:
            # Slime finishes registering options after its custom-args callback.
            # This one flag belongs to its separate mode pre-parser.
            model_parser.parse_args(
                [value for value in request["argv"] if value != "--debug-train-only"]
            )

        if (
            args.use_wandb
            or not args.debug_train_only
            or args.mtp_num_layers
            or args.update_weight_transport != "nccl"
        ):
            raise ValueError(
                "persistent worker requires protocol-owned rollouts and memory weight transfer"
            )
        config = request["config"]
        self.resident_rollout = config["resident_rollout"]
        if args.colocate != config["colocate"] or (
            args.colocate and not (args.offload_train and args.offload_rollout)
        ):
            raise ValueError(
                "worker GPU ownership differs from the reviewed configuration"
            )
        ray.init(
            address="local",
            _node_ip_address="127.0.0.1",
            include_dashboard=False,
            num_gpus=len(request["config"]["cuda_devices"]),
            object_store_memory=8 * 1024**3,
        )
        logging_utils.configure_logger()
        urls = config["rollout_engine_urls"] or [request["serving_url"]]
        engine_type = ray.remote(num_cpus=1)(ExternalSGLangEngine)
        self.engines = [
            engine_type.remote(url, config["timeout_seconds"]) for url in urls
        ]
        if args.colocate:
            from .colocation import ColocatedMemory

            count = config["rollout_num_gpus_per_engine"]
            self.shared_engine_count = min(
                len(self.engines), len(config["cuda_devices"]) // count
            )
            ray.get(
                [
                    engine.validate_colocation.remote(
                        index * count,
                        count,
                        config["max_sequence_length"],
                        # Disk activation changes SGLang's reported model path.
                        request["parent"]["inference_path"],
                    )
                    for index, engine in enumerate(
                        self.engines[: self.shared_engine_count]
                    )
                ]
            )
            self.memory = ColocatedMemory(self._shared_engines)
            # First-update initialization also needs all inference memory freed.
            self.memory.enter_training()
        pgs = create_placement_groups(args)
        self.manager, _ = create_rollout_manager(args, pgs["rollout"])
        self.actor, critic = create_training_models(
            args,
            pgs,
            self.manager,
            actor_cls=persistent_actor(request["config"]["debug_anomaly"]),
        )
        if critic is not None:
            raise ValueError("policy training does not use a critic")
        self.lock = ray.remote(num_cpus=0)(EngineLock).remote()
        self._actors(
            "connect_engines",
            self.engines,
            self.lock,
            request["config"]["rollout_num_gpus_per_engine"],
            config.get("weight_update_host"),
        )
        self.base_model = request["config"]["model_path"]
        states = self._actors("resume_state")
        if request.get("resume_from") and any(
            row["no_load_optim"]
            or row["no_load_rng"]
            or row["scheduler_samples"] <= 0
            or not all(row["optimizer_state_entries"])
            for row in states
        ):
            raise RuntimeError(
                "native checkpoint did not restore optimizer/scheduler/RNG state"
            )

    def update(self, request):
        if request.get("guidance", {}).get("refresh_each_minibatch") and not request[
            "config"
        ].get("trainer_scoring"):
            return self.update_with_refreshed_guidance(request)
        return self.update_frozen(request)

    def update_with_refreshed_guidance(self, request):
        from ....artifacts import ArtifactStore
        from .minibatch_guidance import (
            guidance_metrics,
            minibatch_requests,
            refresh_guidance,
        )

        control = Path(os.environ["SPLICE_TRAIN_REQUEST"])
        store = ArtifactStore(control.parent)
        rows, summaries, samples = [], [], []
        for mini in minibatch_requests(request):
            root = store.path(
                f"guidance/{request['update_id']}/minibatch_{mini['optimizer_minibatch']:02d}"
            )
            refresh_guidance(mini, ArtifactStore(root))
            # The preceding call completes weight synchronization before the
            # next mini is scored. Microbatches within one mini keep fixed g.
            summaries.append(self.update_frozen(mini))
            native = store.read_json("native_optimizer_metrics.json")
            if len(native) != 1:
                raise RuntimeError("teacher refresh must bracket one native update")
            native[0].update(guidance_metrics(mini["guidance"]))
            native[0]["train/optimizer_minibatch"] = float(mini["optimizer_minibatch"])
            native[0]["train/step"] = float(mini["rollout_id"] + 1)
            rows.extend(native)
            samples.extend(
                {**r, "sample_index": r["original_sample_index"]}
                for r in mini["guidance"]["samples"]
            )
        store.write_json("native_optimizer_metrics.json", rows)
        store.write_json(
            "refreshed_guidance.json",
            {
                **request["guidance"],
                "scoring_status": "complete",
                "samples": sorted(samples, key=lambda r: r["sample_index"]),
            },
        )
        summary = aggregate_optimizer_metrics(rows)
        # Startup is reported only once; later minibatches instead report
        # rollout-release time. Preserve both without requiring identical keys.
        for key in sorted({key for row in summaries for key in row}):
            if key.startswith("runtime/") and key not in summary:
                summary[key] = sum(row.get(key, 0.0) for row in summaries)
        return summary

    def update_frozen(self, request):
        from ....artifacts import ArtifactStore
        from .config import training_batch_layout

        control = Path(os.environ["SPLICE_TRAIN_REQUEST"])
        store = ArtifactStore(control.parent)
        store.write_json(control.name, request)
        transition_started = time.monotonic()
        initializing = self.actor is None
        if self.actor is None:
            self.start(request)
        elif self.memory is not None:
            self.memory.enter_training()
        release_seconds = time.monotonic() - transition_started
        started = time.monotonic()
        self._actors("prepare_update", request)
        data = self.ray.get(self.manager.generate.remote(request["rollout_id"]))
        rows = self.ray.get(self.actor.async_train(request["rollout_id"], data))
        released_rollout_refs = release_rollout_object_refs(data)
        del data
        metrics = [row for rank_rows in rows for row in rank_rows]
        expected = (
            training_batch_layout(request, request["config"])[2]
            if "config" in request
            else 1
        )
        if len(metrics) != expected:
            raise RuntimeError(
                f"expected {expected} native optimizer updates, got {len(metrics)}"
            )
        guidance = request.get("guidance", {})
        if (
            request.get("config", {}).get("trainer_scoring")
            and request["phase"] == "contrastive"
        ):
            from .minibatch_guidance import guidance_metrics

            samples = [
                row
                for path in store.path(f"guidance/{request['update_id']}").glob(
                    "rank_*.json"
                )
                for row in json.loads(path.read_text())
            ]
            samples.sort(key=lambda row: row["sample_index"])
            store.write_json(
                "refreshed_guidance.json",
                {
                    **guidance,
                    "scoring_status": "complete",
                    "samples": samples,
                    "scoring_backend": "trainer",
                    "old_source": "trainer_batch_start",
                    "use_tis": False,
                },
            )
            for index, row in enumerate(metrics, 1):
                row.update(
                    guidance_metrics(
                        {
                            "samples": [
                                s for s in samples if s["optimizer_minibatch"] == index
                            ]
                        }
                    )
                )
                row["train/optimizer_minibatch"] = float(index)
                row["train/step"] = float(request["parent"]["optimizer_step"] + index)
        if guidance.get("mode") == "grpo" or (
            guidance.get("mode") == "mixed_grpo_bare_csd"
            and not guidance.get("refresh_each_minibatch")
        ):
            # No teachers on an empty-K or stopped-probe batch. Explicit zeros
            # keep native curves continuous without implying missing samples.
            for row in metrics:
                row.update(
                    {
                        f"train/{key}": 0.0
                        for key in (
                            "gamma_mean",
                            "gamma_p95",
                            "gamma_p99",
                            "gamma_saturated_fraction",
                            "guidance_saturated_fraction",
                        )
                    }
                )
        store.write_json("native_optimizer_metrics.json", metrics)
        summary = aggregate_optimizer_metrics(metrics)
        summary["runtime/released_rollout_object_refs"] = float(released_rollout_refs)
        summary["runtime/update_seconds"] = time.monotonic() - started
        summary[
            "runtime/trainer_start_seconds"
            if initializing
            else "runtime/rollout_release_seconds"
        ] = release_seconds
        started = time.monotonic()
        sync_seconds = 0.0

        def synchronize():
            nonlocal sync_seconds
            sync_started = time.monotonic()
            self._actors("synchronize_policy")
            sync_seconds = time.monotonic() - sync_started

        if self.memory is not None and not self.resident_rollout:
            self.memory.leave_training(
                request["update_id"],
                synchronize=synchronize,
            )
        elif not self.resident_rollout:
            self._engines("set_policy_version", request["update_id"])
            synchronize()
            self._engines("verify", request["update_id"])
        summary["runtime/weight_sync_seconds"] = sync_seconds
        summary["runtime/rollout_resume_and_verify_seconds"] = (
            time.monotonic() - started - sync_seconds
        )
        return summary

    def publish(self, version):
        self._engines("set_policy_version", version)
        if self.memory is not None:
            # The coordinator has drained all decodes. Slime's tensor updater
            # uses IPC on shared GPUs and NCCL on the other four replicas.
            self._resident_engines("pause_generation")
            self._resident_engines("flush_cache")
            self.memory.leave_training(
                version, synchronize=lambda: self._actors("synchronize_policy")
            )
            self._resident_engines("continue_generation")
        else:
            self._actors("synchronize_policy")

    def save(self, request):
        from ....artifacts import ArtifactStore
        from .checkpoint import complete_hf_checkpoint

        if self.memory is not None:
            self.memory.enter_training()
        self._actors("save_checkpoint_to", request)
        ArtifactStore(request["training_path"]).ensure_json(
            "splice_native_state.json", self._actors("recovery_state")
        )
        ArtifactStore(request["inference_path"]).ensure_json(
            "splice_completion.json",
            complete_hf_checkpoint(self.base_model, request["inference_path"]),
        )
        if self.memory is not None:
            self.memory.leave_training(request["policy_version"])

    def close(self):
        if self.ray is not None:
            try:
                if self.actor is not None:
                    self._actors("disconnect_engine")
                if self.manager is not None:
                    self.ray.get(self.manager.dispose.remote())
            finally:
                self.ray.shutdown()


def main():
    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    trainer = Trainer()
    try:
        run_commands((line.strip() for line in sys.stdin if line.strip()), trainer)
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
