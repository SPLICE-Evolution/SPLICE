"""Offline integration check with injected responses; no model or GPU required."""

import json
import tempfile
from pathlib import Path

from splice.artifacts import ArtifactStore
from splice.benchmarks.livemathematicianbench.executor import (
    LiveMathematicianBenchExecutor,
)
from splice.benchmarks.livemathematicianbench.plugin import LiveMathematicianBench
from splice.core.models import ModelState, Split
from splice.methods.splice import Splice, SpliceUpdater
from splice.methods.splice.editor import SkillDocFileEditor
from splice.protocols import (
    SpliceJointEvolution,
    SpliceJointEvolutionConfig,
    StaticEvaluation,
)
from splice.runtime.inference import ChatResult, OpenAICompatibleConfig

KNOWLEDGE = "# Arithmetic\n\nAdd the two operands, then select the matching option."


class InjectedResponses:
    """Deterministic responses exercise the interfaces, not model quality."""

    config = OpenAICompatibleConfig(
        base_url="http://127.0.0.1:1/v1", model="offline-fixture"
    )

    def complete(self, **request):
        if "messages" in request:
            if not request.get("tools"):
                knows_rule = KNOWLEDGE in request["messages"][0]["content"]
                return ChatResult(
                    content=r"\boxed{A}" if knows_rule else r"\boxed{B}",
                    finish_reason="stop",
                )
            count = sum(message["role"] == "tool" for message in request["messages"])
            name, arguments = (
                ("Write", {"path": "SKILL.md", "content": KNOWLEDGE})
                if count == 0
                else ("Finish", {"rationale": "Saved the complete rule."})
            )
            return ChatResult(
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    {
                        "id": f"call-{count}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    },
                ),
            )
        stage = request["stage"].rsplit("/", 1)[-1]
        if stage == "prompt_revision":
            value = {
                "prompts": [
                    {
                        "branch_id": branch,
                        "strategy": f"Inspect the complete arithmetic evidence using approach {branch}.",
                        "rationale": "Vary the analysis order.",
                    }
                    for branch in request["payload"]["branch_ids"]
                ]
            }
        elif stage == "doc_propose":
            value = {
                "proposal": KNOWLEDGE,
                "sources": [row.attempt_id for row in request["evidence"]],
                "rationale": "The arithmetic operation was missing.",
            }
        elif stage == "doc_edit":
            value = {
                "content": KNOWLEDGE,
                "rationale": "Keep a complete standalone rule.",
            }
        elif stage == "consolidation_propose":
            value = {
                "proposal": KNOWLEDGE,
                "rationale": "Retain the rule supported by branch replays.",
            }
        else:
            raise AssertionError(f"unexpected stage: {stage}")
        errors = request["validator"](value)
        assert not errors, errors
        return value


def check(root):
    for index, split in enumerate(Split):
        folder = root / "data" / "splits" / split.value
        folder.mkdir(parents=True)
        rows = [
            {
                "id": f"{split.value}-{n}",
                "question": f"What is {10 * index + n} + 1?",
                "choices": [
                    {"label": label, "text": str(10 * index + n + 1 + offset)}
                    for offset, label in enumerate("ABCDE")
                ],
                "answer": "A",
            }
            for n in range(2)
        ]
        (folder / "items.json").write_text(json.dumps(rows))
    client = InjectedResponses()
    store = ArtifactStore(root / "run")
    benchmark = LiveMathematicianBench(
        split_root=root / "data/splits",
        data_root=root / "data",
        executor=LiveMathematicianBenchExecutor(client=client),
    )
    method = Splice(
        updater=SpliceUpdater(
            client, store=store, editor=SkillDocFileEditor(client, store=store)
        )
    )
    initial = method.initialize(ModelState(version="offline-fixture"))
    config = SpliceJointEvolutionConfig(
        steps=1,
        train_batch_size=2,
        selection_size=2,
        max_concurrency=1,
        branches=3,
        feedback_top_k=2,
    )
    state, history = SpliceJointEvolution(
        benchmark=benchmark, method=method, store=store, config=config
    ).run(initial=initial)
    assert len(history) == 1 and history[0].accepted
    assert state.skill.content == KNOWLEDGE
    assert store.exists("steps/step_0001/commit.json")
    # A new protocol instance recovers the committed boundary without model calls.
    client.complete = lambda **kw: (_ for _ in ()).throw(
        AssertionError("replayed completed boundary")
    )
    restored, _ = SpliceJointEvolution(
        benchmark=benchmark, method=method, store=store, config=config
    ).run(initial=initial)
    assert restored == state
    client.complete = InjectedResponses().complete
    score = StaticEvaluation(benchmark=benchmark, method=method, store=store).run(
        state=restored, size=2
    )
    assert score.task_count == 2 and score.hard == 1.0
    assert not store.path("debug").exists()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="splice-smoke-") as directory:
        check(Path(directory))
    print(
        "PASS: offline evolution, replay selection, committed-boundary recovery, and evaluation"
    )
