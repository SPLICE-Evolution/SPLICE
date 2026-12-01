"""Observable terminal environment feedback, separate from protected evaluation."""

import math

ENVIRONMENT_OUTCOME_SCHEMA = "splice.environment-outcome.v1"


def validate_environment_outcome(value):
    """Reject absent/ambiguous scores; zero is a valid numerical observation."""
    if not isinstance(value, dict) or value.get("schema") != ENVIRONMENT_OUTCOME_SCHEMA:
        raise ValueError("Expected current structured environment outcome")
    if value.get("source") != "environment":
        raise ValueError("Environment outcome source differs")
    for key in ("benchmark", "attempt_id", "task_id", "completion_reason"):
        if not isinstance(value.get(key), str) or not value[key]:
            raise ValueError(f"Environment outcome requires {key}")
    if type(value.get("valid_for_learning")) is not bool:
        raise ValueError("Environment outcome requires learning validity")
    for key in ("score_min", "score_max"):
        if type(value.get(key)) not in (int, float) or not math.isfinite(value[key]):
            raise ValueError(f"Environment outcome requires finite {key}")
    if not -1 <= value["score_min"] < value["score_max"] <= 1:
        raise ValueError("Environment outcome scale must fit native [-1, 1]")
    if not value["valid_for_learning"]:
        if value.get("score") is not None or value.get("objective_success") is not None:
            raise ValueError("Unusable outcome must not assert a score or success")
        return dict(value)
    score = value.get("score")
    if type(score) not in (int, float) or not math.isfinite(score):
        raise ValueError("Environment outcome requires a finite score")
    if not value["score_min"] <= score <= value["score_max"]:
        raise ValueError("Environment outcome score outside declared scale")
    if type(value.get("objective_success")) is not bool:
        raise ValueError("Environment outcome requires objective success")
    return dict(value)
