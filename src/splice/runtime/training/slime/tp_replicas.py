"""Keep duplicated Qwen linear-attention parameters identical across TP ranks."""


def mark_replicated_attention_parameters(model_chunks, attention_type):
    """Select full attention replicas for Megatron's existing gradient AVG.

    The pinned Qwen plugin gathers the full input and duplicates the attention
    computation on each TP rank. Its gradients therefore need averaging, not
    the SUM used for parameters whose computation is sequence partitioned.
    Mark the live model parameters after native initialization: gradient
    finalization reads these attributes before every optimizer step.
    """
    parameters = {}
    for chunk in model_chunks:
        for module in chunk.modules():
            if not isinstance(module, attention_type):
                continue
            for name, parameter in module.named_parameters():
                if not parameter.requires_grad:
                    continue
                if getattr(parameter, "tensor_model_parallel", False) or getattr(
                    parameter, "sequence_parallel", False
                ):
                    raise RuntimeError(
                        f"Qwen attention parameter is no longer a full TP replica: {name}"
                    )
                parameters[id(parameter)] = parameter
    if not parameters:
        raise RuntimeError(
            "Qwen TP gradient synchronization found no attention replicas"
        )
    # Validate the entire selection before changing any reduction attributes.
    # This changes no parameter, master weight, optimizer state, or checkpoint.
    for parameter in parameters.values():
        parameter.average_gradients_across_tp_domain = True
