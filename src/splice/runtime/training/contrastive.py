"""Frozen sampled-token knowledge guidance; no environmental or reward judgments."""

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ContrastiveConfig:
    coefficient: float = 0.2
    ratio_clip: float = 0.2
    refresh_each_minibatch: bool = False
    joint_logprob_threshold: float | None = None
    token_gate: str = "adaptive"

    def __post_init__(self):
        validate_token_gate(self.token_gate)
        if (
            not all(math.isfinite(x) for x in (self.coefficient, self.ratio_clip))
            or self.coefficient < 0
            or not 0 < self.ratio_clip < 1
        ):
            raise ValueError("invalid contrastive loss settings")
        if type(self.refresh_each_minibatch) is not bool:
            raise ValueError("refresh_each_minibatch must be a boolean")
        if self.joint_logprob_threshold is not None and (
            type(self.joint_logprob_threshold) not in (int, float)
            or not math.isfinite(self.joint_logprob_threshold)
            or self.joint_logprob_threshold > 0
        ):
            raise ValueError("joint_logprob_threshold must be finite and nonpositive")


def low_probability_mask(bare, positive, *, threshold):
    """Keep a token supported by either current context; equality is retained.

    These are native selected-token log probabilities, not rollout/top-p
    probabilities. This mask has no gradient and changes no loss denominator.
    """
    import torch

    if (
        type(threshold) not in (int, float)
        or not math.isfinite(threshold)
        or threshold > 0
    ):
        raise ValueError("mask threshold must be finite and nonpositive")
    if bare.shape != positive.shape:
        raise ValueError("mask teacher and student tokens must align exactly")
    if not bool(torch.isfinite(bare).all() & torch.isfinite(positive).all()):
        raise ValueError("mask teacher and student log probabilities must be finite")
    return (torch.maximum(bare.detach(), positive.detach()) >= threshold).detach()


def validate_token_gate(mode):
    if mode not in ("adaptive", "zero", "one"):
        raise ValueError("token_gate must be adaptive, zero, or one")


def guidance_components(best, worst, old, *, token_gate="adaptive"):
    """Freeze u, v, gamma=clip(-uv,0,1), and tanh(u-gamma*v)."""
    validate_token_gate(token_gate)
    if best is None and worst is not None:
        raise ValueError("a negative teacher requires a positive teacher")
    positive = old if best is None else best
    negative = old if worst is None else worst
    if len(positive) != len(old) or len(negative) != len(old):
        raise ValueError("teacher and student tokens must align exactly")
    if any(not math.isfinite(x) for seq in (positive, negative, old) for x in seq):
        raise ValueError("teacher and student log probabilities must be finite")
    u = [p - base for p, base in zip(positive, old, strict=True)]
    v = [q - base for q, base in zip(negative, old, strict=True)]
    gate = [max(0.0, min(1.0, -p * q)) for p, q in zip(u, v, strict=True)]
    if token_gate != "adaptive":
        gate = [0.0 if token_gate == "zero" else 1.0] * len(u)
    return {
        "positive_gap": u,
        "negative_gap": v,
        "gate": gate,
        "signal": [math.tanh(p - g * q) for p, q, g in zip(u, v, gate, strict=True)],
    }


def guidance(best, worst, old, *, token_gate="adaptive"):
    return guidance_components(best, worst, old, token_gate=token_gate)["signal"]


def clipped_surrogate(current, old, signal, *, clip):
    """Unreduced PPO-style auxiliary loss; masks/reduction belong to the trainer."""
    import torch

    ratio = torch.exp(current - old.detach())
    frozen = signal.detach()
    return -torch.minimum(ratio * frozen, ratio.clamp(1 - clip, 1 + clip) * frozen)
