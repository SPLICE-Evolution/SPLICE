"""One continuous background search and one mature knowledge slot."""

import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from threading import Condition, Event, Thread, current_thread

from ..core.models import ModelState, Split
from ..core.rollouts import RolloutPlan, RolloutSpec
from ..core.serialization import (
    episode_result_from_dict,
    method_state_from_dict,
    to_primitive,
)
from ..methods.splice.evidence import training_evidence
from ..runtime.errors import DistillationContractError, DistillationProviderBlocked
from .async_experience import choose_experience
from .async_negative import remember_rejection
from .internalization import empty_knowledge, record_knowledge_revision
from .joint_selection import select_common_gain_tasks
from .splice_contrastive_training import content
from .splice_joint_evolution import selected_replay_pairs, shared_views


class ContinuousEvolution:
    def __init__(self, protocol, state):
        self.protocol, self.store = protocol, protocol.store
        self.benchmark = protocol.method.background_benchmark
        self.state = deepcopy(state)
        self.state.setdefault("completed_rounds", 0)
        # Saving weights takes time while search continues. Preserve that later
        # evidence, but allocate fresh artifact IDs after restoring the sealed
        # logical state; do not reuse a round written after its checkpoint.
        self.state["next_round"] = max(
            [
                self.state["next_round"],
                *(
                    int(path.name.removeprefix(prefix)) + 1
                    for directory, prefix in (
                        ("background", "round_"),
                        ("joint", "step_"),
                    )
                    for path in self.store.path(directory).glob(f"{prefix}*")
                ),
            ]
        )
        self.condition, self.stopping = Condition(), Event()
        self.error = None
        self.thread = Thread(
            target=self.run, name="splice-continuous-evolution", daemon=True
        )

    def start(self):
        self.thread.start()

    def snapshot(self):
        with self.condition:
            return deepcopy(self.state)

    def publish(self, reference):
        with self.condition:
            if reference not in self.state["publications"]:
                self.state["publications"].append(reference)
                self.condition.notify_all()

    def request_reset(self, requested, *, snapshot):
        """Record a decision; return whether its search generation is current."""
        with self.condition:
            if snapshot["generation"] != self.state["generation"]:
                return False
            target = None
            if requested:
                mature = snapshot["mature"]
                if mature is None:
                    return True
                target = {
                    "generation": mature["generation"],
                    "skill": deepcopy(mature["best"]["skill"]),
                }
                if not self.reset_target_is_current(target):
                    return True
            self.state["reset_requested"] = target
            self.condition.notify_all()
            return True

    def reset_target_is_current(self, target):
        # Called under the condition lock. An accepted draft that is not mature
        # yet also deserves publication and foreground admission before reset.
        mature = self.state["mature"]
        return (
            target["generation"] == self.state["generation"]
            and mature is not None
            and mature["generation"] == target["generation"]
            and mature["best"]["skill"] == target["skill"]
            and self.state["best"]["skill"] == target["skill"]
        )

    def reset_at_window_boundary(self):
        target = self.state["reset_requested"]
        if target is None:
            return
        if self.reset_target_is_current(target):
            generation = self.state["generation"] + 1
            best = empty_knowledge(
                method_state_from_dict(self.state["best"]), generation
            )
            self.state.update(
                best=to_primitive(best),
                best_score=None,
                mature=None,
                rejected_roots=[],
                generation=generation,
            )
        self.state["reset_requested"] = None
        self.store.write_json("background/progress.json", self.state)

    def stop(self):
        self.stopping.set()
        with self.condition:
            self.condition.notify_all()

        if self.thread.is_alive() and current_thread() is not self.thread:
            self.thread.join()

    def check(self):
        if self.error is not None:
            raise self.error

    def run(self):
        try:
            while not self.stopping.is_set():
                with self.condition:
                    if self.state["window"] is None:
                        self.reset_at_window_boundary()
                        publications = (
                            self.store.read_json(ref)
                            for ref in reversed(self.state["publications"])
                        )
                        window = choose_experience(
                            publications, size=self.protocol.config.train_batch_size
                        )
                        if window is None:
                            self.condition.wait(timeout=1)
                            continue
                        self.state["window"] = {**window, "completed_rounds": 0}
                    window = deepcopy(self.state["window"])
                    round_id = self.state["next_round"]
                    self.state["next_round"] += 1
                    generation_id = self.state["generation"]
                try:
                    result = self.round(window, round_id)
                except (DistillationContractError, DistillationProviderBlocked) as exc:
                    self.store.write_json(
                        f"background/round_{round_id:06d}/failed.json",
                        {"type": type(exc).__name__, "error": str(exc)},
                    )
                    # An incomplete editor response supplies neither a candidate
                    # nor a rejected round. Keep the accepted bank and maturity.
                    continue
                if result is None:
                    break
                with self.condition:
                    if generation_id != self.state["generation"]:
                        continue
                    self.state.update(result)
                    self.state["completed_rounds"] += 1
                    self.state["window"]["completed_rounds"] += 1
                    if (
                        self.state["window"]["completed_rounds"]
                        >= self.protocol.config.window_min_rounds
                    ):
                        self.state["mature"] = {
                            "best": deepcopy(self.state["best"]),
                            "best_score": deepcopy(self.state["best_score"]),
                            "rejected_roots": list(self.state["rejected_roots"]),
                            "round": round_id,
                            "generation": generation_id,
                        }
                        self.state["window"] = None
                    self.store.write_json("background/progress.json", self.state)
                    self.condition.notify_all()
        except BaseException as exc:
            self.error = exc
            self.store.write_json(
                "background/error.json", {"type": type(exc).__name__, "error": str(exc)}
            )
            with self.condition:
                self.condition.notify_all()

    def rollout(self, state, originals, *, round_id, root, split):
        """Replay the selected episode's original task, replicate and initial seed."""
        attempts = []
        for original in originals:
            row = original["episode"]
            identity = row["metadata"]["rollout_identity"]
            task = next(
                t
                for t in self.benchmark.load_tasks(split)
                if t.task_id == row["task_id"]
            )
            context = self.protocol.method.prepare_context(task, state)
            context = replace(
                context,
                metadata={
                    **context.metadata,
                    "rollout_role": "policy" if split == Split.TRAIN else "evaluation",
                    "rollout_seed": identity["seed"],
                    "draft": True,
                },
            )
            attempts.append(
                RolloutSpec(
                    attempt_id=f"{root.replace('/', '-')}-{row['task_id']}-rep{row['replicate_index']}",
                    task_id=row["task_id"],
                    group_id=f"{root}-{row['task_id']}",
                    replicate_index=row["replicate_index"],
                    seed=identity["seed"],
                    policy_version="background-draft",
                    skill_version=state.skill.version if content(state) else None,
                    context=context,
                )
            )
        plan = RolloutPlan(
            batch_id=root.replace("/", "-"),
            split=split,
            step=round_id,
            attempts=tuple(attempts),
        )
        episodes = self.benchmark.rollout_plan(
            plan,
            state=replace(state, model=ModelState("background-draft")),
            output_dir=self.store.path(f"{root}/episodes"),
            max_concurrency=self.protocol.config.background_concurrency,
        )
        if any(not episode.valid_for_scoring for episode in episodes):
            raise RuntimeError(f"background rollout failed: {root}")
        score = self.benchmark.aggregate(episodes)
        versions = sorted(
            {
                self.store.read_json(ref)["policy_version"]
                for episode in episodes
                for ref in episode.metadata.get("policy_turn_refs", [])
            }
        )
        self.store.write_json(f"{root}/draft_versions.json", versions)
        self.store.write_json(f"{root}/results.json", episodes)
        self.store.write_json(f"{root}/score.json", score)
        return episodes, score

    def validation(self, state, round_id, root):
        batch = self.protocol.validation_batch
        originals = [
            {
                "episode": {
                    "task_id": task,
                    "replicate_index": rep,
                    "metadata": {"rollout_identity": {"seed": batch.seed}},
                }
            }
            for task in batch.task_ids
            for rep in range(batch.replicate_count)
        ]
        return self.rollout(
            state, originals, round_id=round_id, root=root, split=Split.SELECTION
        )[1]

    def round(self, window, round_id):
        protocol = self.protocol
        root = f"background/round_{round_id:06d}"
        started = time.time()
        source = method_state_from_dict(window["source"])
        train = [
            episode_result_from_dict(row["episode"])
            for row in window["representatives"]
        ]
        self.store.write_json(f"{root}/editing_parent_state.json", source)
        self.store.write_json(f"{root}/train/results.json", train)
        experiences = [self.benchmark.project_evidence(episode) for episode in train]
        generation, branches = protocol.method.generate_branches(
            parent=source,
            experiences=experiences,
            views=shared_views(experiences, n=protocol.config.branches),
            step=round_id,
            group_statistics={
                r.attempt_id: chosen["group_statistics"]
                for r, chosen in zip(train, window["representatives"], strict=True)
            },
        )
        generation["source_knowledge"] = content(source)
        self.store.write_json(f"{root}/branch_generation.json", generation)
        if self.stopping.is_set():
            return None

        def replay(item):
            name, state = item
            return name, self.rollout(
                state,
                window["representatives"],
                round_id=round_id,
                root=f"{root}/replays/{name}",
                split=Split.TRAIN,
            )[0]

        with ThreadPoolExecutor(max_workers=protocol.config.branches) as pool:
            results = dict(pool.map(replay, branches.items()))
        selection = select_common_gain_tasks(
            train, results, k=protocol.config.feedback_top_k
        )
        self.store.write_json(f"{root}/replays/selection.json", selection)
        pairs = selected_replay_pairs(
            train,
            results,
            selection,
            project=lambda row: (
                training_evidence(self.benchmark.project_evidence(row)).payload
            ),
        )
        if self.stopping.is_set():
            return None
        with self.condition:
            target = method_state_from_dict(self.state["best"])
            best_score = self.state["best_score"]
            rejected = list(self.state["rejected_roots"])
        self.store.write_json(f"{root}/parent_state.json", target)
        updated = protocol.method.finalize_replays(
            parent=target,
            generation=generation,
            selection=selection,
            pairs=pairs,
            step=round_id,
        ).candidate
        record_knowledge_revision(
            self.store, parent=target, candidate=updated, root=root
        )
        score, status = None, "no_update"
        if content(updated) != content(target):
            if self.stopping.is_set():
                return None
            # A reset best has no cached empty score; establish it once per reset.
            if best_score is None:
                best_score = to_primitive(
                    self.validation(target, round_id, f"{root}/baseline_val")
                )
            score = to_primitive(
                self.validation(updated, round_id, f"{root}/candidate_val")
            )
            status = (
                "accepted"
                if score["hard"] > best_score["hard"]
                and score["soft"] >= best_score["soft"]
                else "rejected"
            )
        self.store.write_json(
            f"{root}/gate.json",
            {
                "status": status,
                "candidate_score": score,
                "historical_best_score": best_score,
                "score_semantics": "draft",
                "source_knowledge": content(source),
                "started_at": started,
                "completed_at": time.time(),
            },
        )
        if status == "accepted":
            target, best_score = updated, score
        rejected = remember_rejection(rejected, root, status)
        return {
            "best": to_primitive(target),
            "best_score": best_score,
            "rejected_roots": rejected,
        }
