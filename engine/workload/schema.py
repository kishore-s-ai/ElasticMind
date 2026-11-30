import math


WORKLOAD_SCHEMA_VERSION = "1.0"

TASK_CLASS_SHORT_FACTUAL = "short_factual"
TASK_CLASS_INSTRUCTION_FOLLOWING = "instruction_following"
TASK_CLASS_CONSTRAINT_HEAVY = "constraint_heavy"
TASK_CLASS_LONG_CONTEXT = "long_context"

TASK_CLASSES = frozenset({
    TASK_CLASS_SHORT_FACTUAL,
    TASK_CLASS_INSTRUCTION_FOLLOWING,
    TASK_CLASS_CONSTRAINT_HEAVY,
    TASK_CLASS_LONG_CONTEXT
})


class WorkloadValidationError(ValueError):
    pass


def _is_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
    ):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validate_integer(value, name, minimum):
    if not _is_integer(value) or value < minimum:
        raise WorkloadValidationError(
            f"{name} must be an integer >= {minimum}."
        )
    return value


def _validate_terms(value, name):
    if value is None:
        return []
    if not isinstance(value, list):
        raise WorkloadValidationError(f"{name} must be a list of strings.")
    for term in value:
        if not isinstance(term, str):
            raise WorkloadValidationError(
                f"{name} must contain only strings."
            )
    return list(value)


def normalize_workload(workload):
    if not isinstance(workload, dict):
        raise WorkloadValidationError("Workload must be a dictionary.")

    workload_id = workload.get("workload_id")
    if not isinstance(workload_id, str) or not workload_id.strip():
        raise WorkloadValidationError(
            "workload_id must be a nonblank string."
        )

    prompt = workload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise WorkloadValidationError("prompt must be a nonblank string.")

    task_class = workload.get("task_class")
    if task_class is not None and task_class not in TASK_CLASSES:
        raise WorkloadValidationError("task_class is not supported.")

    prompt_length_estimate = workload.get("prompt_length_estimate")
    if prompt_length_estimate is None:
        prompt_length_estimate = len(prompt)
    else:
        prompt_length_estimate = _validate_integer(
            prompt_length_estimate,
            "prompt_length_estimate",
            0
        )

    context_requirements = workload.get("context_requirements")
    if context_requirements is not None:
        context_requirements = _validate_integer(
            context_requirements,
            "context_requirements",
            0
        )

    latency_budget_ms = workload.get("latency_budget_ms")
    if latency_budget_ms is not None:
        if not _is_number(latency_budget_ms) or latency_budget_ms <= 0:
            raise WorkloadValidationError(
                "latency_budget_ms must be a finite number > 0."
            )

    max_output_tokens = workload.get("max_output_tokens")
    if max_output_tokens is not None:
        max_output_tokens = _validate_integer(
            max_output_tokens,
            "max_output_tokens",
            1
        )

    required_terms = _validate_terms(
        workload.get("required_terms"),
        "required_terms"
    )
    forbidden_terms = _validate_terms(
        workload.get("forbidden_terms"),
        "forbidden_terms"
    )

    metadata = workload.get("metadata")
    if metadata is None:
        metadata = {}
    elif not isinstance(metadata, dict):
        raise WorkloadValidationError("metadata must be a dictionary.")
    else:
        metadata = dict(metadata)

    return {
        "workload_id": workload_id,
        "prompt": prompt,
        "task_class": task_class,
        "prompt_length_estimate": prompt_length_estimate,
        "context_requirements": context_requirements,
        "latency_budget_ms": latency_budget_ms,
        "max_output_tokens": max_output_tokens,
        "required_terms": required_terms,
        "forbidden_terms": forbidden_terms,
        "metadata": metadata
    }
