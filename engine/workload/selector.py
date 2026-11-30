from engine.workload.classifier import classify_workload
from engine.workload.features import extract_features
from engine.workload.schema import (
    WorkloadValidationError,
    normalize_workload
)


_CONTEXT_SAFETY_FACTOR = 0.9

_PREFERRED_THREADS = {
    "short_factual": 2,
    "instruction_following": 4,
    "constraint_heavy": 4,
    "long_context": 8
}


def _is_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _read_configuration(configuration):
    if not isinstance(configuration, dict):
        raise WorkloadValidationError("Configuration must be a dictionary.")

    generation_settings = configuration.get("generation_settings")
    runtime_settings = configuration.get("runtime_settings")
    if not isinstance(generation_settings, dict):
        generation_settings = {}
    if not isinstance(runtime_settings, dict):
        runtime_settings = {}

    context_size = generation_settings.get(
        "context_size",
        configuration.get("context_size")
    )
    max_tokens = generation_settings.get(
        "max_tokens",
        configuration.get("max_tokens")
    )
    threads = runtime_settings.get(
        "threads",
        configuration.get("threads", 1)
    )

    if not _is_integer(context_size) or context_size <= 0:
        raise WorkloadValidationError(
            "context_size must be a positive integer."
        )
    if not _is_integer(max_tokens) or max_tokens <= 0:
        raise WorkloadValidationError(
            "max_tokens must be a positive integer."
        )
    if not _is_integer(threads) or threads <= 0:
        raise WorkloadValidationError("threads must be a positive integer.")

    name = configuration.get("name", "")
    if name is None:
        name = ""
    elif not isinstance(name, str):
        name = str(name)

    return context_size, max_tokens, threads, name


def _enumerate_configurations(configurations):
    try:
        return list(enumerate(configurations))
    except TypeError as exc:
        raise WorkloadValidationError(
            "Configurations must be iterable."
        ) from exc


def _requirements(workload):
    normalized = normalize_workload(workload)
    features = extract_features(normalized)
    workload_class = classify_workload(normalized)
    required_context = (
        features["context_requirement_tokens"]
        + features["max_output_tokens"]
    ) * _CONTEXT_SAFETY_FACTOR
    required_output = features["max_output_tokens"]
    return workload_class, required_context, required_output


def _deficits(context_size, max_tokens, required_context, required_output):
    return (
        max(0.0, required_context - context_size),
        max(0.0, required_output - max_tokens)
    )


def configuration_score(workload, configuration):
    workload_class, required_context, required_output = _requirements(workload)
    context_size, max_tokens, threads, _ = _read_configuration(configuration)
    context_deficit, output_deficit = _deficits(
        context_size,
        max_tokens,
        required_context,
        required_output
    )
    preferred_threads = _PREFERRED_THREADS.get(workload_class, 2)
    thread_deviation = abs(threads - preferred_threads)

    if context_deficit == 0.0 and output_deficit == 0.0:
        score = (
            1000.0
            - thread_deviation * 10.0
            - context_size * 0.001
            - max_tokens * 0.01
        )
    else:
        score = -(
            context_deficit
            + output_deficit
            + thread_deviation * 0.01
        )

    return round(score, 6)


def filter_configurations(workload, configurations):
    _, required_context, required_output = _requirements(workload)
    scored = []

    for index, configuration in _enumerate_configurations(configurations):
        context_size, max_tokens, _, name = _read_configuration(configuration)
        deficits = _deficits(
            context_size,
            max_tokens,
            required_context,
            required_output
        )
        scored.append((deficits, name, index, configuration))

    feasible = [
        item[3] for item in scored
        if item[0] == (0.0, 0.0)
    ]
    if feasible:
        return feasible

    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in scored]


def select_configurations(workload, configurations, maximum_candidates=None):
    if maximum_candidates is not None:
        if (
            not _is_integer(maximum_candidates)
            or maximum_candidates <= 0
        ):
            raise WorkloadValidationError(
                "maximum_candidates must be a positive integer."
            )

    scored = []
    for index, configuration in _enumerate_configurations(configurations):
        score = configuration_score(workload, configuration)
        _, _, _, name = _read_configuration(configuration)
        scored.append((-score, name, index, configuration))

    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    candidates = [item[3] for item in scored]
    if maximum_candidates is None:
        return candidates
    return candidates[:maximum_candidates]


def select_configuration(workload, configurations):
    candidates = select_configurations(workload, configurations)
    return candidates[0] if candidates else None
