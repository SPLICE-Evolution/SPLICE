"""Teacher-forcing on exact student token prefixes, conditioned only on knowledge."""

import math
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict

from .chat import template_messages
from .contrastive import guidance_components


class KnowledgeTeachers:
    def __init__(self, *, capture, store, workers, rollout_with_skill=False):
        self.capture, self.store, self.workers = (capture, store, workers)
        if rollout_with_skill:
            raise ValueError("only mixed rollout with bare CSD is supported")
        self.rollout_with_skill = False

    def score(self, *, batch, episodes, best, worst, config, root, reward_gate=None):
        if reward_gate is not None:
            from .mixed_rollout import score_mixed

            return score_mixed(
                self,
                batch=batch,
                episodes=episodes,
                best=best,
                worst=worst,
                config=config,
                root=root,
                reward_gate=reward_gate,
            )
        deferred = (
            config.refresh_each_minibatch and bool(best) and bool(config.coefficient)
        )
        mode = "contrastive" if worst is not None else "positive_sd" if best else "grpo"
        if worst is not None and (not best):
            raise ValueError("worst cannot be enabled without best")
        if self.capture.policy_version != batch.policy_version:
            raise ValueError("self-teachers must use the student's frozen checkpoint")
        identity = {
            "batch": batch,
            "best": best,
            "worst": worst,
            "mode": mode,
            "config": asdict(config),
            "teacher_policy": batch.policy_version,
            "behavior_context": "bare",
            "csd_context": "bare",
            "scoring": "deferred_to_optimizer_minibatch"
            if deferred
            else "batch_frozen",
        }
        self.store.ensure_json(f"{root}/identity.json", identity)
        refs = {row.attempt_id: row.metadata["policy_turn_refs"] for row in episodes}
        jobs = []
        for rollout in batch.rollouts:
            if (rollout.skill_version is not None) != False:
                raise ValueError(
                    "student skill context differs from configured rollout"
                )
            for index, (turn, ref) in enumerate(
                zip(rollout.turns, refs[rollout.attempt_id], strict=True)
            ):
                jobs.append((len(jobs), rollout.attempt_id, index, turn, ref))

        def score_turn(job):
            position, attempt, index, turn, ref = job
            prefix = f"{root}/sample_{position:06d}"
            self.store.ensure_json(
                f"{prefix}/identity.json",
                {
                    "attempt_id": attempt,
                    "turn": index,
                    "trace_ref": ref,
                    "trace": turn,
                    "sample_index": position,
                },
            )
            request_ref = ref.replace("/turn_", "/request_")
            request = self.store.read_json(request_ref)
            if request["policy_version"] != batch.policy_version:
                raise ValueError("capture request belongs to another policy")
            messages = template_messages(request["messages"])
            template = request["template"]
            original = tuple(
                self.capture.tokenizer.apply_chat_template(
                    messages, tokenize=True, return_dict=False, **template
                )
            )
            if original != turn.prompt_ids:
                raise ValueError(
                    "reconstructed student prompt differs from captured tokens"
                )
            bare = deepcopy(messages)
            scores = {"empty_student": list(turn.output_logprobs)}
            conditions = ((("empty_student", None),) if deferred else ()) + (
                ("best", best),
                ("worst", worst),
            )
            scoring_requests = {}
            for label, doc in conditions:
                if not doc and label != "empty_student":
                    scores[label] = None
                    continue
                teacher = deepcopy(bare)
                if doc:
                    extra = "\n\n" + doc
                    if teacher and teacher[0]["role"] == "system":
                        if not isinstance(teacher[0]["content"], str):
                            raise ValueError(
                                "teacher guidance requires a text system message"
                            )
                        teacher[0]["content"] += extra
                    else:
                        teacher.insert(0, {"role": "system", "content": extra.strip()})
                prompt_ids = tuple(
                    self.capture.tokenizer.apply_chat_template(
                        teacher, tokenize=True, return_dict=False, **template
                    )
                )
                ids = prompt_ids + turn.output_ids
                if len(ids) >= self.capture.config.context_window:
                    raise ValueError("teacher input exceeds the frozen context budget")
                payload = {
                    "input_ids": list(ids),
                    "return_logprob": True,
                    "logprob_start_len": len(prompt_ids) - 1,
                    "sampling_params": {
                        "max_new_tokens": 0,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": -1,
                    },
                }
                if deferred:
                    scoring_requests[label] = payload
                    scores[label] = list(turn.output_logprobs)
                    continue
                self.store.ensure_json(
                    f"{prefix}/{label}/request.json",
                    {
                        "messages": teacher,
                        "request": payload,
                        "policy_version": batch.policy_version,
                        "output_start": len(prompt_ids),
                        "output_ids": turn.output_ids,
                    },
                )
                response_ref = f"{prefix}/{label}/response.json"
                if self.store.exists(response_ref):
                    raw = self.store.read_json(response_ref)
                else:
                    raw = self.capture.request(
                        payload, policy_version=batch.policy_version
                    )
                    self.store.write_json(response_ref, raw)
                rows = raw["meta_info"]["input_token_logprobs"]
                expected = ids[len(prompt_ids) - 1 :]
                if tuple((row[1] for row in rows)) != expected:
                    raise ValueError(
                        "teacher logprob token IDs or offsets differ from requested prefix"
                    )
                values = [row[0] for row in rows[1:]]
                if len(values) != len(turn.output_ids) or any(
                    (
                        not isinstance(v, (int, float)) or not math.isfinite(v)
                        for v in values
                    )
                ):
                    raise ValueError(
                        "teacher omitted finite probabilities for student tokens"
                    )
                scores[label] = values
            components = guidance_components(
                scores["best"],
                scores["worst"],
                scores["empty_student"],
                token_gate=config.token_gate,
            )
            result = {
                "sample_index": position,
                "attempt_id": attempt,
                "turn": index,
                "best_logprobs": scores["best"],
                "worst_logprobs": scores["worst"],
                "empty_student_logprobs": scores["empty_student"],
                **components,
                "output_ids": turn.output_ids,
            }
            if deferred:
                result["scoring_requests"] = scoring_requests
            self.store.ensure_json(f"{prefix}/guidance.json", result)
            return result

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            rows = list(pool.map(score_turn, jobs))
        result = {
            "mode": mode,
            "config": asdict(config),
            "samples": rows,
            "behavior_context": "bare",
            "csd_context": "bare",
            "negative_teacher_used": bool(worst),
            "refresh_each_minibatch": deferred,
            "scoring_status": "pending" if deferred else "complete",
        }
        self.store.ensure_json(f"{root}/guidance.json", result)
        return result
