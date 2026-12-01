"""Explicit training supervision for knowledge generation; never actor context."""

from ...core.models import Split
from ...runtime.distillation import MethodEvidence
from ..evidence import target_system_prompt, target_user_prompt

PUBLIC_FEEDBACK = {
    "livemathematicianbench": ("predicted_answer", "parse_success"),
    "spreadsheetbench": ("n_pass", "n_cases"),
    "livecodebench": ("tests_passed", "tests_total", "error_code"),
    "webshop": ("final_reward", "done", "environment_info"),
}


def training_evidence(row):
    if row.split is not Split.TRAIN:
        raise ValueError("SPLICE knowledge generation accepts only TRAIN executions")
    feedback = row.execution_feedback
    # Dataset labels do not determine the task interface. Built-in adapters keep
    # their original public-field whitelist; external adapters own their public
    # execution_feedback projection. Never source feedback from metadata.
    adapter = row.metadata.get("benchmark_adapter", row.benchmark)
    return MethodEvidence(
        attempt_id=row.attempt_id,
        adapter="splice.training-rollout.v3",
        payload={
            "attempt_id": row.attempt_id,
            "task_id": row.task_id,
            "benchmark": row.benchmark,
            "task_type": row.task_type,
            "split": row.split.value,
            "step": row.step,
            "public_task": row.public_task,
            "target_system_prompt": target_system_prompt(row),
            "target_user_prompt": target_user_prompt(row),
            "actor_input_contract": row.agent_context["input_contract"],
            "trajectory": list(row.observable_trajectory),
            "final_observable_action": row.final_observable_action,
            "execution_feedback": None
            if feedback is None
            else {
                k: feedback[k]
                for k in PUBLIC_FEEDBACK.get(adapter, feedback)
                if k in feedback
            },
            "outcome": row.outcome,
            "training_reference": row.protected_target_diff,
        },
    )


def unique_input_contracts(evidence):
    contracts = []
    for row in evidence:
        contract = row.payload.get("actor_input_contract")
        if not contract:
            continue
        match = next((c for c in contracts if c["contract"] == contract), None)
        if match is None:
            match = {"contract": contract, "source_attempt_ids": []}
            contracts.append(match)
        if row.attempt_id not in match["source_attempt_ids"]:
            match["source_attempt_ids"].append(row.attempt_id)
    return contracts
