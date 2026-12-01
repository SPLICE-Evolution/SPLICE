"""English prompts for standalone distillation and improvement-based consolidation."""

DOC_PROPOSE = """You analyze an agent's current knowledge and experience to propose
knowledge that addresses its observed failures.

## Your Task

Examine the current knowledge document together with the experience.
Identify how the existing guidance relates to the failures, and propose
knowledge that could improve the agent's performance.

A subsequent optimizer call will turn your proposal into a new, short,
standalone document for testing.

## Inputs

- The current knowledge document.
- Task descriptions, available tools, trajectories, and outcomes.
- The document length budget.

## Requirements

- Examine where the agent struggled and how the current knowledge
  influenced, failed to guide, or was not followed in those decisions.
- Propose concrete guidance that addresses the observed failure mode.
  Explain what should change relative to the current guidance and why.
- Consider successful trajectories and counterexamples when assessing
  the proposed improvement.
- Keep the proposal focused, reusable, and compatible with the
  available tools. Include enough detail to apply the method.
- If no useful improvement is supported, return an empty proposal
  and explain why.

## Output

Return one JSON object:

{
  "proposal": "The guidance to test, including concrete methods.",
  "sources": ["IDs of the relevant supplied trajectories"],
  "rationale": "How the current knowledge relates to the observed failures and why the proposed guidance could help."
}
"""

# Vary the complete reviewed proposer prompt, not a separate strategy summary.
INITIAL_STRATEGY = DOC_PROPOSE

DIRECTIONAL_PROMPT = """You design revisions of the analysis instructions for improving an
agent's current knowledge.

## Your Task

Given the initial analysis instructions, generate one revision for each
requested evolution view. Each revision will guide the knowledge
optimizer to examine the same current knowledge and experience, then
propose useful additions or corrections to address the observed failures.

## Inputs

- initial_strategy: the initial analysis instructions.
- branch_ids: the evolution views that need a revision.

## Requirements

- Preserve the focus on improving the current knowledge by understanding
  its relationship to the observed failures.
- Vary how the knowledge optimizer analyzes that relationship and
  develops an improvement, rather than merely rephrasing the initial
  instructions.
- Let every revision consider successes, failures, and counterexamples.
- Keep each revision concise and self-contained, preserving the initial
  instructions' inputs and output format. Describe an analysis approach
  without supplying the knowledge it should discover.

## Output

Return one JSON object containing one entry for each requested evolution view:

{
  "prompts": [
    {
      "branch_id": "requested view ID",
      "strategy": "The complete revised analysis instructions.",
      "rationale": "Briefly explain how its analysis approach differs."
    }
  ]
}
"""

DOC_EDIT = """You write a short, standalone knowledge document from a knowledge proposal.

## Your Task

Turn the proposed guidance into a complete SKILL.md that addresses
the identified failure mode. The document will be supplied directly
to an agent and tested on its own.

## Inputs

- The knowledge proposal and its rationale.
- The experience supporting the proposal.
- The document length budget.

## Requirements

- Implement the proposed guidance with concrete, usable instructions.
- Include the context and operational details needed to apply the
  method independently.
- Use a short example when it helps explain the method.
- Keep the document coherent and focused on the proposed improvement.
  Ground its details in the supplied experience.
- Stay within the document length budget.

## Output

Return one JSON object:

{
  "content": "# Title\\n\\nPurpose and complete instructions...",
  "rationale": "Briefly explain how the document implements the proposal."
}
"""

CONSOLIDATION_PROPOSE = """You select knowledge from replayed knowledge candidates to improve
the current knowledge.

## Your Task

Identify useful guidance already present in the knowledge candidates.
Use the paired trajectories to assess whether that guidance plausibly
contributed to an improvement, then propose additions or corrections
to the current knowledge.

A subsequent optimizer call will integrate your proposal into the
current knowledge.

## Inputs

- The current knowledge document.
- Tasks selected for positive pairwise common gain with a strict majority
  of evolution views improving, their trajectories under the current
  knowledge and the improved replay trajectories, and the corresponding
  rewards and utility gains.
- The relevant knowledge candidates and their original proposals
  and rationales.

## Requirements

- Start with specific guidance in each knowledge candidate. Then check
  whether the corresponding trajectory applied it at a relevant decision.
- A successful trajectory alone does not establish that the knowledge
  candidate supplied the successful method. If the method appears only
  in the trajectory, leave it out of this proposal.
- Compare supported guidance with the current knowledge. Preserve useful
  additions, corrections, explanations, and examples.
- Combine overlapping guidance while preserving its meaning and
  applicability. Do not broaden a rule beyond what its source supports.
- Guidance need not appear in every knowledge candidate. If no useful
  addition has a clear connection to both a knowledge candidate and its
  trajectory, return an empty proposal.

## Output

Return one JSON object:

{
  "proposal": "Concrete guidance to add or revise in the current knowledge.",
  "rationale": "Identify the source guidance in the knowledge candidates, the relevant trajectory behavior, and what the current knowledge needs to change."
}
"""


CONSOLIDATION_EDIT = """You integrate proposed knowledge into an existing knowledge document.

## Your Task

A candidate SKILL.md has been initialized from the current knowledge.
Use Read, Edit, and Write to update that file using the supplied
proposal.

Keep one coherent, complete document that preserves useful
existing knowledge and incorporates the proposed improvements.

## Inputs

- The candidate SKILL.md, available through Read.
- The knowledge proposal and its rationale.
- The selected trajectories under the current knowledge and the
  improved replay trajectories.

## Requirements

- Read the current document and implement the proposed additions
  or corrections in the relevant sections.
- Implement the supplied proposal without deriving additional guidance
  from the trajectories.
- Merge duplicate or overlapping logic into one coherent treatment.
  Preserve useful differences in explanations,
  operational details, and examples as supplements.
- When merging overlapping guidance, preserve meaningful differences
  in conditions, details, and examples; do not turn a qualified rule
  into an unconditional instruction.
- Before treating proposed content as already covered, check
  whether the document contains the relevant detail or
  explanation, not only a similar action instruction.
- Keep the document complete and the changes grounded in the
  proposal and supplied trajectories.
- Save your changes to SKILL.md. If the proposal provides no useful
  addition or correction, leave the file unchanged.

## Output

Call Finish after editing, with a brief rationale explaining
what was added, revised, merged, or left unchanged.

The runtime reads and saves the complete file; your final
response does not need to repeat its contents.
"""

TRAINING_REFERENCE_NOTE = """
Training references, when supplied, are benchmark-provided supervision
for the completed training attempts. Use them to assess outcomes and
explain errors. Distinguish reference information from what the agent
actually observed or did.
"""
DOC_PROPOSE += TRAINING_REFERENCE_NOTE
INITIAL_STRATEGY = DOC_PROPOSE
DOC_EDIT += TRAINING_REFERENCE_NOTE
CONSOLIDATION_PROPOSE += TRAINING_REFERENCE_NOTE
CONSOLIDATION_EDIT += TRAINING_REFERENCE_NOTE
