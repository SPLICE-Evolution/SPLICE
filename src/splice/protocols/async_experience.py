"""Recent TRAIN experience, one representative episode per task; no new samples."""

from itertools import chain
from statistics import mean, median


def choose_experience(publications, *, size):
    """Publications are newest first. Fill only from the same source knowledge."""
    publications = iter(publications)
    latest = next(publications, None)
    if latest is None:
        return None
    source = latest["parent"]
    source_text = source["skill"]["content"] if source["skill"] else ""
    selected, seen = [], set()
    for publication in chain([latest], publications):
        parent = publication["parent"]
        text = parent["skill"]["content"] if parent["skill"] else ""
        if text != source_text:
            continue
        groups = {}
        for row in publication["episodes"]:
            groups.setdefault(row["task_id"], []).append(row)
        ranked = []
        for task, rows in groups.items():
            if task in seen:
                continue
            # An older occurrence must never replace a newer all-success group.
            seen.add(task)
            condition = [
                r
                for r in rows
                if bool(r["metadata"]["rollout_identity"]["skill_version"])
                == bool(source_text)
            ]
            usable = [
                r
                for r in condition
                if r["valid_for_learning"] and r["valid_for_scoring"] and r["soft"] < 1
            ]
            if not usable:
                continue
            midpoint = median(r["soft"] for r in usable)
            representative = min(
                usable, key=lambda r: (abs(r["soft"] - midpoint), r["replicate_index"])
            )
            rewards = [r["soft"] for r in condition]
            stats = {
                "soft_rewards": rewards,
                "mean_soft": mean(rewards),
                "min_soft": min(rewards),
                "max_soft": max(rewards),
                "bare_soft_rewards": [
                    r["soft"]
                    for r in rows
                    if not r["metadata"]["rollout_identity"]["skill_version"]
                ],
                "skill_soft_rewards": [
                    r["soft"]
                    for r in rows
                    if r["metadata"]["rollout_identity"]["skill_version"]
                ],
            }
            informative = any(0 < r < 1 for r in rewards) or min(rewards) < max(rewards)
            ranked.append(
                (
                    not informative,
                    mean(rewards),
                    task,
                    {
                        "episode": representative,
                        "group_statistics": stats,
                        "publication": publication["root"],
                        "batch": publication["batch"],
                    },
                )
            )
        for _, _, _, chosen in sorted(ranked):
            selected.append(chosen)
            if len(selected) == size:
                return {"source": source, "representatives": selected}
    return {"source": source, "representatives": selected} if selected else None
