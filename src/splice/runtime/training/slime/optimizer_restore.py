"""Avoid duplicate TE 2.10 Adam moments when restoring FP32 master parameters."""


def install_fp32_state_restore(torch, fused_adam):
    original = fused_adam.load_state_dict
    if getattr(original, "_splice_fp32_restore", False):
        return

    def load_state_dict(optimizer, state_dict):
        params = [p for group in optimizer.param_groups for p in group["params"]]
        plain_fp32 = (
            params
            and not optimizer.master_weights
            and not optimizer.capturable
            and all(p.dtype == torch.float32 for p in params)
            and all(
                optimizer.name_to_dtype_map[name] == torch.float32
                for name in ("exp_avg", "exp_avg_sq")
            )
            and all(
                set(state) <= {"exp_avg", "exp_avg_sq"}
                and all(
                    value is not None and value.dtype == torch.float32
                    for value in state.values()
                )
                for state in state_dict["state"].values()
            )
        )
        if plain_fp32:
            # TE calls the same base loader, then recreates all moment tensors
            # to repair dtype conversion for low-precision parameters. Megatron
            # gives this optimizer FP32 master parameters and FP32 moments, so
            # that second allocation is unnecessary (and OOMs on 9B restore).
            return torch.optim.Optimizer.load_state_dict(optimizer, state_dict)
        return original(optimizer, state_dict)

    load_state_dict._splice_fp32_restore = True
    fused_adam.load_state_dict = load_state_dict
