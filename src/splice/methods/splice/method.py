"""Single-document SPLICE with protocol-owned rollout, selection and commits."""

from dataclasses import replace

from ...core.models import AgentContext, MethodState, SkillState, UpdateResult
from ..base import Method
from .document import (
    REPRESENTATION,
    files_from_skill,
    truncate_knowledge,
    validate_files,
)


class Splice(Method):
    name = "splice"

    def __init__(self, *, updater=None):
        self.updater = updater

    def initialize(self, model):
        return MethodState(
            method=self.name,
            revision=0,
            model=model,
            skill=SkillState(
                version="splice-knowledge-initial",
                content="",
                entries=({"path": "SKILL.md", "content": ""},),
                metadata={"representation": REPRESENTATION},
            ),
            metadata={
                "batch_only": True,
                "evolution_protocol": "splice_joint_evolution",
            },
        )

    def prepare_context(self, task, state):
        return AgentContext(
            skill=files_from_skill(state.skill)["SKILL.md"],
            metadata={"knowledge_version": state.skill.version},
        )

    def update(self, *, parent, experiences, step):
        raise RuntimeError("SPLICE requires its shared-rollout evolution protocol")

    def generate_branches(
        self, *, parent, experiences, views, step, group_statistics=None
    ):
        if self.updater is None:
            raise RuntimeError("SPLICE updater is not configured")
        generation = self.updater.generate(
            parent=parent,
            experiences=experiences,
            views=views,
            step=step,
            **(
                {"group_statistics": group_statistics}
                if group_statistics is not None
                else {}
            ),
        )
        states = {
            b["branch_id"]: self.knowledge_state(
                parent,
                {"SKILL.md": b["content"]},
                step=step,
                suffix=f"-{b['branch_id']}",
                max_chars=self.updater.knowledge_max_chars,
            )
            for b in generation["branches"]
        }
        return generation, states

    def finalize_replays(self, *, parent, generation, selection, pairs, step):
        files, details = self.updater.finalize(
            parent=parent,
            generation=generation,
            selection=selection,
            pairs=pairs,
            step=step,
        )
        return UpdateResult(
            candidate=self.knowledge_state(
                parent, files, step=step, max_chars=self.updater.knowledge_max_chars
            ),
            details=details,
        )

    @staticmethod
    def knowledge_state(parent, files, *, step, suffix="", max_chars=6000):
        validate_files(files)
        content = truncate_knowledge(files["SKILL.md"], max_chars)
        return replace(
            parent,
            revision=parent.revision + 1,
            skill=SkillState(
                version=f"splice-knowledge-step{step:04d}{suffix}",
                content=content,
                entries=({"path": "SKILL.md", "content": content},),
                metadata={"representation": REPRESENTATION, "source_step": step},
            ),
        )
