"""Shopping goals resolved only from public environment observations."""

import re

_INSTRUCTION_PATTERN = re.compile(
    r"(?:^|\[SEP\]|\n)\s*Instruction:\s*"
    r"(?:\[SEP\]\s*)?"
    r"(?P<instruction>.*?)"
    r"(?=(?:\[SEP\]|\n)\s*(?:\[button\]\s*)?Search\b|$)",
    flags=re.IGNORECASE | re.DOTALL,
)


def instruction_from_trajectory(trajectory) -> str:
    for row in trajectory:
        observation = row.get("observation")
        if not isinstance(observation, str):
            continue
        match = _INSTRUCTION_PATTERN.search(observation)
        if match is not None:
            instruction = re.sub(
                r"(?:\s*\[SEP\]\s*)+$",
                "",
                match.group("instruction").strip(),
                flags=re.IGNORECASE,
            ).strip()
            if instruction:
                return instruction
    return ""


def normalize_instruction(instruction) -> str:
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("WebShop needs its public instruction")
    return instruction.replace("\r\n", "\n").replace("\r", "\n")


def validate_instruction(expected, trajectory) -> None:
    observed = instruction_from_trajectory(trajectory)
    if normalize_instruction(observed) != normalize_instruction(expected):
        raise RuntimeError(
            "WebShop public reset goal differs from its task instruction"
        )
