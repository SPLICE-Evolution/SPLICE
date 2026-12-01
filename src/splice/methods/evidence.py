"""Complete actor prompts projected into SPLICE training evidence."""

from ..core.models import EvidenceRecord


def target_system_prompt(evidence: EvidenceRecord) -> str:
    value = evidence.agent_context.get("target_system_prompt")
    if str(value or "").strip():
        return str(value)
    method = evidence.agent_context.get("method")
    if isinstance(method, dict):
        return "\n\n".join(
            str(method.get(key) or "").strip()
            for key in ("system", "skill", "retrieval")
            if str(method.get(key) or "").strip()
        )
    return ""


def target_user_prompt(evidence: EvidenceRecord) -> str:
    value = evidence.agent_context.get("target_user_prompt")
    if str(value or "").strip():
        return str(value)
    values = evidence.agent_context.get("target_user_prompts")
    if isinstance(values, (list, tuple)):
        return "\n\n---\n\n".join(str(item) for item in values if str(item).strip())
    for row in evidence.observable_trajectory:
        if row.get("role") == "user" and str(row.get("content") or "").strip():
            return str(row["content"])
    return ""
