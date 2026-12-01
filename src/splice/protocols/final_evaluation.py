"""Repeated final evaluations of one frozen policy and knowledge state."""

from statistics import mean

from ..core.serialization import to_primitive


def validate_final_test_seeds(seeds, *, test_seed, test_size):
    seeds = tuple(seeds)
    if seeds and (
        any(type(seed) is not int for seed in seeds)
        or len(set(seeds)) != len(seeds)
        or seeds[0] != test_seed
        or not test_size
    ):
        raise ValueError(
            "final_test_seeds requires unique integer seeds, test_size > 0, "
            "and test_seed as its first seed"
        )
    return seeds


def record_final_test_seeds(store, state, evaluations):
    """Keep seed-level evidence; repeats are not independent trained models."""
    rows = to_primitive(evaluations)
    labels = tuple(rows[0]["conditions"])
    if any(tuple(row["conditions"]) != labels for row in rows):
        raise ValueError("final evaluation conditions differ across seeds")
    payload = {
        "schema": "splice.final-test-seeds.v1",
        "frozen_state": state,
        "evaluations": rows,
        "mean_scores": {
            label: {
                metric: mean(row["conditions"][label]["score"][metric] for row in rows)
                for metric in ("soft", "hard")
            }
            for label in labels
        },
        "training_replicates": 1,
        "evaluation_replicates": len(rows),
    }
    store.ensure_json("test/final_seed_evaluations.json", payload)
    return payload
