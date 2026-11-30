import re

from engine.workload.features import extract_features
from engine.workload.schema import (
    TASK_CLASS_CONSTRAINT_HEAVY,
    TASK_CLASS_INSTRUCTION_FOLLOWING,
    TASK_CLASS_LONG_CONTEXT,
    TASK_CLASS_SHORT_FACTUAL,
    normalize_workload
)


_INSTRUCTION_CUES = (
    "summarize",
    "explain",
    "compare",
    "write",
    "list",
    "generate",
    "answer",
    "identify",
    "classify",
    "rewrite"
)

_INSTRUCTION_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(cue) for cue in _INSTRUCTION_CUES) + r")\b"
)
_FORMATTING_PATTERN = re.compile(
    r"(?m)^[ \t]*(?:\d+[.)]|[-*])[ \t]+"
)


def classify_workload(workload):
    normalized = normalize_workload(workload)
    if normalized["task_class"] is not None:
        return normalized["task_class"]

    features = extract_features(normalized)

    if (
        features["context_requirement_tokens"] >= 768
        or features["prompt_chars"] >= 2500
    ):
        return TASK_CLASS_LONG_CONTEXT

    if (
        features["required_terms_count"]
        + features["forbidden_terms_count"] >= 2
        or features["constraint_count"] >= 3
    ):
        return TASK_CLASS_CONSTRAINT_HEAVY

    prompt = normalized["prompt"].lower()
    if _INSTRUCTION_PATTERN.search(prompt) or _FORMATTING_PATTERN.search(prompt):
        return TASK_CLASS_INSTRUCTION_FOLLOWING

    return TASK_CLASS_SHORT_FACTUAL
