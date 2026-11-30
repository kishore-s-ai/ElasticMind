import math
import re

from engine.workload.schema import normalize_workload


_CONSTRAINT_CUES = (
    "must",
    "exactly",
    "only",
    "no",
    "avoid",
    "include",
    "ensure",
    "before",
    "after",
    "format",
    "bullet",
    "json",
    "concise",
    "steps",
    "list"
)

_CONSTRAINT_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(cue) for cue in _CONSTRAINT_CUES) + r")\b"
)


def estimate_tokens(text):
    if not isinstance(text, str) or not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def extract_features(workload):
    normalized = normalize_workload(workload)
    prompt = normalized["prompt"]

    prompt_chars = len(prompt)
    word_count = len(prompt.split())
    line_count = prompt.count("\n") + 1
    estimated_prompt_tokens = estimate_tokens(prompt)
    context_requirement_tokens = max(
        normalized["context_requirements"] or 0,
        estimated_prompt_tokens
    )
    required_terms_count = len(normalized["required_terms"])
    forbidden_terms_count = len(normalized["forbidden_terms"])
    constraint_count = len(_CONSTRAINT_PATTERN.findall(prompt.lower()))
    latency_budget_ms = normalized["latency_budget_ms"]
    if latency_budget_ms is None:
        latency_budget_ms = 10000.0
    max_output_tokens = normalized["max_output_tokens"]
    if max_output_tokens is None:
        max_output_tokens = 128

    complexity_score = round(
        estimated_prompt_tokens * 0.01
        + constraint_count * 0.5
        + (required_terms_count + forbidden_terms_count) * 0.25
        + line_count * 0.05,
        6
    )

    return {
        "workload_id": normalized["workload_id"],
        "prompt": prompt,
        "task_class": normalized["task_class"],
        "prompt_chars": prompt_chars,
        "word_count": word_count,
        "line_count": line_count,
        "estimated_prompt_tokens": estimated_prompt_tokens,
        "context_requirement_tokens": context_requirement_tokens,
        "required_terms_count": required_terms_count,
        "forbidden_terms_count": forbidden_terms_count,
        "constraint_count": constraint_count,
        "latency_budget_ms": latency_budget_ms,
        "max_output_tokens": max_output_tokens,
        "complexity_score": complexity_score
    }
