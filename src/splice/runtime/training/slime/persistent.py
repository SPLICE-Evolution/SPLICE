"""One trainer lifetime with explicit live policies and scheduled checkpoints."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import time
import uuid
from contextlib import nullcontext

from ....core.serialization import to_primitive
from ..base import TrainingResult
from ..records import LivePolicy, PolicyCheckpoint, policy_from_mapping
from .config import training_arguments, training_batch_layout
from .retention import require_available
from .session import SlimeSession, _verify_checkpoint


class PersistentSlimeSession(SlimeSession):
    def __init__(self, *, max_updates, **kwargs):
        super().__init__(**kwargs)
        if max_updates < 1:
            self.close()
            raise ValueError("persistent training requires a positive horizon")
        from .recovery import recover_in_place

        try:
            recover_in_place(self.store)
        except BaseException:
            self.close()
            raise
        self.max_updates = max_updates
        self.session_id = "trainer-" + uuid.uuid4().hex
        self.current = None
        self.completed_updates = 0
        self.final = None
        self.process = None
        self.output = None
        self.failed = False
        self.restored = None
        # The injected runner implements the same command/receipt boundary.
        self.command_runner = kwargs.get("runner") or self._command

    def _require_live(self, policy):
        if (
            self.failed
            or policy != self.current
            or policy.session_id != self.session_id
        ):
            raise RuntimeError(
                "live policy is unavailable: the in-memory trainer cannot be resumed"
            )
        if self.process is not None and self.process.poll() is not None:
            self.failed = True
            raise RuntimeError(
                "persistent training worker exited; live state is unavailable"
            )

    def restore_snapshot(self, live_policy, checkpoint, *, completed_updates):
        """Bind the last committed logical policy to its saved native optimizer."""
        if self.current is not None or self.process is not None or self.failed:
            raise RuntimeError("snapshot restore requires a fresh trainer session")
        if not isinstance(live_policy, LivePolicy) or not isinstance(
            checkpoint, PolicyCheckpoint
        ):
            raise ValueError("restore requires both live identity and disk checkpoint")
        if any(
            getattr(live_policy, key) != getattr(checkpoint, key)
            for key in (
                "policy_version",
                "base_model_id",
                "reference_path",
                "optimizer_step",
                "backend_revision",
            )
        ):
            raise ValueError("snapshot does not represent the committed live policy")
        if (
            type(completed_updates) is not int
            or not 0 < completed_updates <= self.max_updates
        ):
            raise ValueError("restored batch cursor exceeds the configured horizon")
        if checkpoint.backend_revision != self.config.revision:
            raise ValueError("recovery checkpoint uses a different training backend")
        require_available(self.store, checkpoint, training=True)
        _verify_checkpoint(checkpoint)
        worker = self.store.path("training/worker")
        if worker.exists():
            history = self.store.path(
                f"training/worker-history/{live_policy.session_id}"
            )
            if history.exists():
                raise RuntimeError(
                    "restore worker history already exists; use the complete recovery bundle"
                )
            history.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(worker, history)
        self.restored = {
            "live_policy": live_policy,
            "checkpoint": checkpoint,
            "completed_updates": completed_updates,
        }
        self.completed_updates = completed_updates

    def _restored_parent(self, policy):
        return (
            self.current is None
            and self.restored is not None
            and policy == self.restored["live_policy"]
        )

    def activate(self, policy):
        if self._restored_parent(policy):
            self.weights.activate(self.restored["checkpoint"])
        elif isinstance(policy, LivePolicy):
            self._require_live(policy)
            actual = self.weights._request("get_weight_version")
            if actual.get("weight_version") != policy.policy_version:
                raise RuntimeError("SGLang lost the synchronized live policy")
        elif (
            self.current is not None
            and policy.policy_version == self.current.policy_version
        ):
            # Saving a checkpoint does not change the already active weights.
            self._require_live(self.current)
            if (
                self.weights._request("get_weight_version").get("weight_version")
                != policy.policy_version
            ):
                raise RuntimeError("SGLang lost the final live policy")
        else:
            if self.current is not None:
                raise RuntimeError(
                    "a persistent trainer cannot rewind to a different policy"
                )
            require_available(self.store, policy)
            self.weights.activate(policy)
        self.capture_client.bind(
            policy_version=policy.policy_version,
            base_url=self.capture_client.config.base_url,
        )
        self.store.write_json("training/active_policy.json", policy)

    def _update(self, update_id, parent, phase, **payload):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", update_id):
            raise ValueError("training update IDs must be semantic path components")
        if (
            self.final is not None
            or self.store.exists("training/final/receipt.json")
            or self.store.exists("training/final/retained.json")
        ):
            raise RuntimeError("the final checkpoint has already been saved")
        root = f"training/updates/{update_id}"
        identity = to_primitive(
            {
                "update_id": update_id,
                "parent": parent,
                "phase": phase,
                "config": self.config,
                **payload,
            }
        )
        self.store.ensure_json(f"{root}/identity.json", identity)
        if self.store.exists(f"{root}/result.json"):
            row = self.store.read_json(f"{root}/result.json")
            policy = policy_from_mapping(row["checkpoint"])
            self._require_live(policy)
            return TrainingResult(policy, row["metrics"])
        restored_parent = self._restored_parent(parent)
        if isinstance(parent, LivePolicy) and not restored_parent:
            self._require_live(parent)
        elif not restored_parent and (
            self.current is not None or parent.optimizer_step != 0
        ):
            raise RuntimeError(
                "training requires an initial policy or a complete recovery checkpoint"
            )
        if self.completed_updates >= self.max_updates:
            raise RuntimeError(
                "persistent trainer exceeded the configured update horizon"
            )
        if self.failed:
            raise RuntimeError(
                "persistent trainer failed; restore its latest complete checkpoint"
            )
        request = {
            **identity,
            "operation": "update",
            "persistent": True,
            "session_id": self.session_id,
            "rollout_id": self.completed_updates,
            "normalize_std": True,
            "max_updates": self.max_updates,
            "training_path": str(self.store.path("training/final/megatron")),
            "inference_path": str(self.store.path("training/final/hf")),
            "serving_url": self.capture_client.config.base_url,
        }
        if restored_parent:
            request["parent"] = to_primitive(self.restored["checkpoint"])
            request["resume_from"] = to_primitive(self.restored)
        if self.current is None:
            request["argv"] = training_arguments(request, self.config)
            argv = request["argv"]
            argv[argv.index("--num-rollout") + 1] = str(self.max_updates)
            # Megatron validates this argument when a save path is configured.
            # Only our explicit final command invokes save_model.
            argv[argv.index("--save-interval") + 1] = str(self.max_updates)
        ref = self.store.ensure_json(f"{root}/request.json", request)
        try:
            if self.config.colocate and not self.config.resident_rollout:
                self.weights.suspend()
            with self._training_gpus():
                self.command_runner(self.store.path(ref))
                if self.config.resident_rollout:
                    publication_started = time.monotonic()
                    publish_ref = self.store.ensure_json(
                        f"{root}/publish/request.json",
                        {
                            "operation": "publish",
                            "session_id": self.session_id,
                            "policy_version": update_id,
                        },
                    )
                    with self.weights.publication(update_id):
                        self.command_runner(self.store.path(publish_ref))
                    self.store.write_json(
                        f"{root}/publish/timing.json",
                        {
                            "drain_and_publish_seconds": time.monotonic()
                            - publication_started,
                        },
                    )
            receipt = self.store.read_json(f"{root}/receipt.json")
            expected = training_batch_layout(request, self.config)[2]
            if (
                receipt["optimizer_steps"] != expected
                or receipt["policy_version"] != update_id
                or receipt["session_id"] != self.session_id
            ):
                raise RuntimeError("worker did not acknowledge the exact live update")
        except BaseException:
            self.failed = True
            raise
        policy = LivePolicy(
            update_id,
            parent.base_model_id,
            parent.reference_path,
            parent.optimizer_step + expected,
            self.config.revision,
            self.session_id,
        )
        self.current = policy
        self.completed_updates += 1
        result = TrainingResult(policy, receipt["metrics"])
        self.store.ensure_json(f"{root}/result.json", result)
        return result

    def persist(self, policy):
        return self._save(policy, final=True)

    def _training_gpus(self):
        if self.config.colocate and self.config.resident_rollout:
            return self.weights.training(
                len(self.config.cuda_devices) // self.config.rollout_num_gpus_per_engine
            )
        return nullcontext()

    def snapshot(self, policy):
        return self._save(policy, final=False)

    def _save(self, policy, *, final):
        root = (
            "training/final"
            if final
            else f"training/snapshots/step_{policy.optimizer_step:04d}"
        )
        if self.store.exists(f"{root}/result.json"):
            checkpoint = PolicyCheckpoint.from_mapping(
                self.store.read_json(f"{root}/result.json")
            )
            if (
                checkpoint.policy_version != policy.policy_version
                or checkpoint.optimizer_step != policy.optimizer_step
            ):
                raise RuntimeError("saved checkpoint belongs to a different policy")
            _verify_checkpoint(checkpoint)
            return checkpoint
        if not isinstance(policy, LivePolicy):
            raise RuntimeError("persistence requires the trained live policy")
        self._require_live(policy)
        if self.final is not None:
            raise RuntimeError("the final checkpoint has already been saved")
        request = {
            "operation": "save" if final else "snapshot",
            "session_id": self.session_id,
            "policy_version": policy.policy_version,
            "rollout_id": self.completed_updates - 1,
            "training_path": str(self.store.path(f"{root}/megatron")),
            "inference_path": str(self.store.path(f"{root}/hf")),
        }
        ref = self.store.ensure_json(f"{root}/request.json", request)
        try:
            if not self.store.exists(f"{root}/receipt.json"):
                if self.config.colocate and not self.config.resident_rollout:
                    self.weights.suspend()
                with self._training_gpus():
                    self.command_runner(self.store.path(ref))
            receipt = self.store.read_json(f"{root}/receipt.json")
            if receipt != {
                "saved": True,
                "policy_version": policy.policy_version,
                "session_id": self.session_id,
            }:
                raise RuntimeError("worker did not acknowledge the saved checkpoint")
            checkpoint = PolicyCheckpoint(
                policy.policy_version,
                policy.base_model_id,
                request["inference_path"],
                request["training_path"],
                policy.reference_path,
                policy.optimizer_step,
                policy.backend_revision,
            )
            _verify_checkpoint(checkpoint)
            if (
                self.config.colocate
                and self.weights._request("get_weight_version").get("weight_version")
                != policy.policy_version
            ):
                raise RuntimeError("snapshot changed the active rollout policy")
        except BaseException:
            self.failed = True
            raise
        self.store.ensure_json(f"{root}/result.json", checkpoint)
        if final:
            self.final = checkpoint
        return checkpoint

    def commit_snapshot(self, checkpoint):
        from .retention import publish_checkpoint

        latest = self.store.read_json("training/recovery/latest.json")
        return publish_checkpoint(
            self.store, checkpoint, self.config, latest, final=False
        )

    def flush_checkpoint_backups(self):
        # Publication is synchronous; the next boundary cannot retire an incomplete copy.
        pass

    def _command(self, request_path):
        if self.process is None:
            if json.loads(request_path.read_text())["operation"] != "update":
                raise RuntimeError("cannot save a trainer that is not running")
            control = self.store.path("training/worker/current_request.json")
            env = self._worker_environment(control)
            env["SPLICE_ROLLOUT_API_KEY"] = self.capture_client.config.api_key
            self.output = self.store.path("training/worker/worker.log")
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self.output = self.output.open("a")
            self.process = subprocess.Popen(
                [
                    self.config.python,
                    "-m",
                    "splice.runtime.training.slime.persistent_worker",
                ],
                env=env,
                stdin=subprocess.PIPE,
                stdout=self.output,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
        if self.process.poll() is not None:
            raise RuntimeError("persistent training worker exited")
        self.store.write_json(
            "training/worker/active_command.json",
            {"request_path": str(request_path.resolve())},
        )
        self.process.stdin.write(str(request_path) + "\n")
        self.process.stdin.flush()
        deadline = time.monotonic() + self.config.timeout_seconds
        receipt = request_path.with_name("receipt.json")
        while not receipt.exists():
            failure_path = request_path.with_name("failure.json")
            if failure_path.exists():
                failure = json.loads(failure_path.read_text())
                message = f"{failure['error_type']}: {failure['message']}"
                print(
                    json.dumps(
                        {
                            "event": "training_worker_failed",
                            "error": message,
                            "failure_path": str(failure_path),
                        }
                    ),
                    flush=True,
                )
                raise RuntimeError(f"persistent training worker failed: {message}")
            if self.process.poll() is not None:
                raise RuntimeError(
                    "persistent training worker exited; inspect training/worker/worker.log"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError("persistent training command timed out")
            time.sleep(0.1)

    def close(self):
        process = getattr(self, "process", None)
        try:
            if process is not None:
                # EOF ends the worker and its private Ray runtime without saving.
                process.stdin.close()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
            if getattr(self, "output", None) is not None:
                self.output.close()
        finally:
            super().close()
