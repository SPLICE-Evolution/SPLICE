"""Per-task reward gates for mixed-context GRPO and bare-only CSD."""

from dataclasses import asdict
from statistics import mean

from .contrastive import guidance_components
from .records import PolicyTrainingBatch


def task_reward_gates(batch, *, batch_threshold=None):
    """Keep the signed gap for switching and its positive part for each task."""
    groups = []
    for group_id, episodes in batch.groups().items():
        bare = [r for r in episodes if r.skill_version is None]
        positive = [r for r in episodes if r.skill_version is not None]
        if positive and (
            len(bare) != len(positive) or len(bare) * 2 != batch.group_size
        ):
            raise ValueError("mixed rollout requires half bare and half K per task")
        if positive and {r.replicate_index for r in bare} != set(
            range(batch.group_size // 2)
        ):
            raise ValueError("the first half of each mixed task must be bare")
        bare_soft = mean(r.reward for r in bare)
        positive_soft = mean(r.reward for r in positive) if positive else None
        gap = positive_soft - bare_soft if positive else 0.0
        groups.append(
            {
                "group_id": group_id,
                "task_id": episodes[0].task_id,
                "bare_soft": bare_soft,
                "positive_soft": positive_soft,
                "bare_hard": mean(float(r.success) for r in bare),
                "positive_hard": mean(float(r.success) for r in positive)
                if positive
                else None,
                "bare_count": len(bare),
                "positive_count": len(positive),
                "delta_soft": gap,
                "csd_weight": max(gap, 0.0),
            }
        )
    positive = [g for g in groups if g["positive_count"]]
    gate = {
        "rule": "positive_per_task_soft_reward_gain",
        "groups": groups,
        "task_count": len(groups),
        "active_tasks": sum(g["csd_weight"] > 0 for g in groups),
        "active_task_fraction": mean(g["csd_weight"] > 0 for g in groups),
        "mean_weight": mean(g["csd_weight"] for g in groups),
        "delta_soft": mean(g["delta_soft"] for g in groups),
        "bare_soft": mean(g["bare_soft"] for g in groups),
        "bare_hard": mean(g["bare_hard"] for g in groups),
        "positive_soft": mean(g["positive_soft"] for g in positive)
        if positive
        else None,
        "positive_hard": mean(g["positive_hard"] for g in positive)
        if positive
        else None,
        "no_usable_reward_signal": all(
            g["bare_soft"] == 0 and g["positive_soft"] in (None, 0) for g in groups
        ),
        "source": "existing_mixed_student_rollouts",
    }
    if batch_threshold is not None:
        enabled = bool(positive) and gate["delta_soft"] > batch_threshold
        gate.update(
            batch_threshold=batch_threshold,
            batch_csd_enabled=enabled,
            csd_disabled_by_batch_gap=bool(positive) and not enabled,
            positive_task_gate_count=gate["active_tasks"],
        )
        gate["groups"] = [
            {
                **group,
                "raw_csd_weight": group["csd_weight"],
                "csd_weight": group["csd_weight"] if enabled else 0.0,
            }
            for group in groups
        ]
        if not enabled:
            gate.update(active_tasks=0, active_task_fraction=0.0, mean_weight=0.0)
    return gate


def normalization(batch, gate):
    """Convert Slime's all-episode mean to an active-task bare-episode mean.

    A complete optimizer minibatch supplies one constant multiplier to every
    microbatch and worker. Native episode token denominators stay unchanged.
    """
    weights = {g["group_id"]: g["csd_weight"] for g in gate["groups"]}
    active = [
        r for r in batch.rollouts if r.skill_version is None and weights[r.group_id] > 0
    ]
    task_ids = {r.group_id for r in active}
    counts = {sum(r.group_id == group for r in active) for group in task_ids}
    if len(counts) > 1:
        raise ValueError("active tasks require equal bare episode counts")
    return {
        "rule": "active_task_count_preserving_reward_gain",
        "scope": "complete_optimizer_minibatch",
        "active_tasks": len(task_ids),
        "active_bare_episodes": len(active),
        "total_episodes": len(batch.rollouts),
        "scale": len(batch.rollouts) / len(active) if active else 0.0,
    }


def score_mixed(teachers, *, batch, episodes, best, worst, config, root, reward_gate):
    """Prepare teachers only for positive-gate bare outputs; keep all GRPO rows."""
    if teachers.rollout_with_skill:
        raise ValueError("mixed rollout cannot use guided-only distillation")
    weights = {g["group_id"]: g["csd_weight"] for g in reward_gate["groups"]}
    eligible = [
        r for r in batch.rollouts if r.skill_version is None and weights[r.group_id] > 0
    ]
    scored = {}
    if best and config.coefficient and eligible:
        bare_batch = PolicyTrainingBatch(
            batch_id=batch.batch_id,
            policy_version=batch.policy_version,
            group_size=batch.group_size // 2,
            rollouts=tuple(eligible),
        )
        ids = {r.attempt_id for r in eligible}
        bare = teachers.score(
            batch=bare_batch,
            episodes=[r for r in episodes if r.attempt_id in ids],
            best=best,
            worst=worst,
            config=config,
            root=f"{root}/bare",
        )
        scored = {(r["attempt_id"], r["turn"]): r for r in bare["samples"]}
    samples = []
    for rollout in batch.rollouts:
        is_bare = rollout.skill_version is None
        for turn_index, turn in enumerate(rollout.turns):
            key = rollout.attempt_id, turn_index
            row = scored.get(key)
            if row is None:
                row = {
                    "attempt_id": rollout.attempt_id,
                    "turn": turn_index,
                    "output_ids": turn.output_ids,
                    "best_logprobs": None,
                    "worst_logprobs": None,
                    "empty_student_logprobs": list(turn.output_logprobs)
                    if is_bare
                    else None,
                    **guidance_components(None, None, turn.output_logprobs),
                    "scoring_status": "skipped",
                }
            samples.append(
                {
                    **row,
                    "sample_index": len(samples),
                    "group_id": rollout.group_id,
                    "rollout_condition": "bare" if is_bare else "best",
                    "csd_eligible": key in scored,
                    "csd_weight": weights[rollout.group_id] if key in scored else 0.0,
                }
            )
    deferred = bool(scored) and config.refresh_each_minibatch
    result = {
        "mode": "mixed_grpo_bare_csd",
        "config": asdict(config),
        "samples": samples,
        "behavior_context": "per_trajectory",
        "csd_context": "bare",
        "negative_teacher_used": bool(worst) and bool(scored),
        "refresh_each_minibatch": deferred,
        "scoring_status": "pending" if deferred else "complete",
        "reward_gate": reward_gate,
        "csd_normalization": normalization(batch, reward_gate),
    }
    teachers.store.ensure_json(
        f"{root}/identity.json",
        {
            "batch": batch,
            "best": best,
            "worst": worst,
            "config": asdict(config),
            "reward_gate": reward_gate,
        },
    )
    teachers.store.ensure_json(f"{root}/guidance.json", result)
    return result
