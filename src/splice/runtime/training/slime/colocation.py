"""GPU ownership transitions at complete, synchronous protocol boundaries."""

from __future__ import annotations


class ColocatedMemory:
    def __init__(self, engines):
        self.engines = engines
        self.phase = "rollout"

    def enter_training(self):
        if self.phase != "rollout":
            raise RuntimeError("GPU ownership is not available for training")
        # A failed transition is terminal: never resume generation on partial state.
        self.phase = "failed"
        self.engines("pause_generation")
        self.engines("flush_cache")
        self.engines("release_memory_occupation")
        self.phase = "training"

    def leave_training(self, version, *, synchronize=None):
        if self.phase != "training":
            raise RuntimeError("GPU ownership is not available for rollout")
        self.phase = "failed"
        # Megatron init/train/save must have offloaded before this call. During
        # IPC transfer, only inference weights and temporary transfer buckets live
        # on GPU; the trainer model and optimizer remain offloaded.
        self.engines("resume_memory_occupation", ["weights"])
        if synchronize is not None:
            self.engines("set_policy_version", version)
            synchronize()
        self.engines("verify", version)
        self.engines("resume_memory_occupation", ["kv_cache", "cuda_graph"])
        self.engines("continue_generation")
        self.phase = "rollout"
