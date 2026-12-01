"""Refresh exact-output teachers between complete native optimizer updates."""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import SimpleNamespace

from ..contrastive import guidance_components
from ..records import PolicyTrainingBatch
from .config import training_batch_layout
from .session import SGLangWeights


def minibatch_requests(request):
    """Keep groups whole, original behavior probabilities, and one-use samples."""
    _, size, count = training_batch_layout(request, request["config"])
    batch = PolicyTrainingBatch.from_mapping(request["batch"])
    groups = list(batch.groups().values())
    per_mini = size // batch.group_size
    serialized = {r["attempt_id"]: r for r in request["batch"]["rollouts"]}
    for index in range(count):
        rolls = [
            r for g in groups[index * per_mini : (index + 1) * per_mini] for r in g
        ]
        attempts = {r.attempt_id for r in rolls}
        samples = [
            r for r in request["guidance"]["samples"] if r["attempt_id"] in attempts
        ]
        mini = deepcopy(request)
        mini["batch"]["rollouts"] = [serialized[r.attempt_id] for r in rolls]
        mini["guidance"]["samples"] = [
            {**r, "original_sample_index": r["sample_index"], "sample_index": j}
            for j, r in enumerate(samples)
        ]
        mini["rollout_id"] = request["parent"]["optimizer_step"] + index
        mini["update_id"] = (
            request["update_id"]
            if index == count - 1
            else f"{request['update_id']}-minibatch{index + 1:02d}"
        )
        mini["teacher_policy_version"] = (
            request["parent"]["policy_version"]
            if index == 0
            else f"{request['update_id']}-minibatch{index:02d}"
        )
        mini["optimizer_minibatch"] = index + 1
        if "reward_gate" in mini["guidance"]:
            from ..mixed_rollout import normalization

            mini["guidance"]["csd_normalization"] = normalization(
                PolicyTrainingBatch.from_mapping(mini["batch"]),
                mini["guidance"]["reward_gate"],
            )
        yield mini


def token_scores(payload, response):
    rows = response["meta_info"]["input_token_logprobs"]
    expected = payload["input_ids"][payload["logprob_start_len"] :]
    if [r[1] for r in rows] != expected:
        raise ValueError("teacher token IDs differ from the exact sampled outputs")
    values = [r[0] for r in rows[1:]]
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError("teacher scoring requires finite token probabilities")
    return values


def refresh_guidance(request, store, *, engine_factory=SGLangWeights):
    """Serving contains theta_j because each preceding update synchronizes it.

    No sampling occurs here; every request has max_new_tokens=0. The response
    replaces guidance's current bare score, never rollout_log_probs/PPO old.
    """
    samples = request["guidance"]["samples"]
    pending = [row for row in samples if row.get("scoring_requests")]
    if not pending:
        request["guidance"]["scoring_status"] = "complete"
        store.ensure_json("guidance.json", request["guidance"])
        return request
    urls = request["config"]["rollout_engine_urls"] or [request["serving_url"]]
    engines = [
        engine_factory(
            SimpleNamespace(
                base_url=url,
                timeout_seconds=request["config"]["timeout_seconds"],
                api_key=os.environ["SPLICE_ROLLOUT_API_KEY"],
            )
        )
        for url in urls
    ]
    version = request["teacher_policy_version"]
    for engine in engines:
        if engine._request("get_weight_version").get("weight_version") != version:
            raise RuntimeError("minibatch teachers do not have the current policy")

    def score_partition(index):
        engine = engines[index]
        for row in pending[index :: len(engines)]:
            scores = {"best": None, "worst": None}
            prefix = f"sample_{row['original_sample_index']:06d}"
            for label, payload in row["scoring_requests"].items():
                store.ensure_json(
                    f"{prefix}/{label}/request.json",
                    {
                        "policy_version": version,
                        "behavior_policy_version": request["batch"]["policy_version"],
                        "request": payload,
                    },
                )
                response = engine._request("generate", payload)
                store.ensure_json(f"{prefix}/{label}/response.json", response)
                scores[label] = token_scores(payload, response)
            row.update(
                best_logprobs=scores["best"],
                worst_logprobs=scores["worst"],
                empty_student_logprobs=scores["empty_student"],
                teacher_policy_version=version,
                **guidance_components(
                    scores["best"],
                    scores["worst"],
                    scores["empty_student"],
                    token_gate=request["guidance"]["config"].get(
                        "token_gate", "adaptive"
                    ),
                ),
            )
            del row["scoring_requests"]
            store.ensure_json(f"{prefix}/guidance.json", row)

    with ThreadPoolExecutor(max_workers=len(engines)) as pool:
        list(pool.map(score_partition, range(len(engines))))
    request["guidance"]["scoring_status"] = "complete"
    store.ensure_json("guidance.json", request["guidance"])
    return request


def guidance_metrics(guidance):
    """Descriptive token statistics across the entire native minibatch."""
    samples = [row for row in guidance["samples"] if row.get("csd_eligible", True)]
    gates = sorted(x for row in samples for x in row["gate"])
    signals = [x for row in samples for x in row["signal"]]
    if not gates:
        return {
            f"train/{key}": 0.0
            for key in (
                "gamma_mean",
                "gamma_p95",
                "gamma_p99",
                "gamma_saturated_fraction",
                "guidance_saturated_fraction",
            )
        }

    def percentile(q):
        p = (len(gates) - 1) * q
        lo = int(p)
        hi = min(lo + 1, len(gates) - 1)
        return gates[lo] + (gates[hi] - gates[lo]) * (p - lo)

    return {
        "train/gamma_mean": math.fsum(gates) / len(gates),
        "train/gamma_p95": percentile(0.95),
        "train/gamma_p99": percentile(0.99),
        "train/gamma_saturated_fraction": sum(g == 1 for g in gates) / len(gates),
        "train/guidance_saturated_fraction": sum(abs(g) >= 0.95 for g in signals)
        / len(signals),
    }
