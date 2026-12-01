import math

from engine.evaluation.execution_labels import (
    CLOUD_EXECUTION,
    LOCAL_CPU_EXECUTION,
    MEASURED,
    resolve_execution_class,
    resolve_measurement_status,
    validate_execution_labels
)


OBJECTIVES = ("quality", "latency", "memory")

DIRECTIONS = {
    "quality": "maximize",
    "latency": "minimize",
    "memory": "minimize"
}

_OBJECTIVE_FIELDS = {
    "quality": "quality",
    "latency": "latency_ms",
    "memory": "memory_mb",
    "latency_ms": "latency_ms",
    "memory_mb": "memory_mb"
}

_COMPLETED = "COMPLETED"


class ParetoError(ValueError):
    pass


def _is_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False


def _get(record, *path):
    current = record
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _first_number(values):
    for value in values:
        if _is_number(value):
            return value
    return None


def _identity(value):
    return None if value is None else value


def extract_metrics(record):
    elapsed_seconds = _get(record, "inference", "elapsed_seconds")
    latency_from_elapsed = (
        elapsed_seconds * 1000
        if _is_number(elapsed_seconds)
        else None
    )

    return {
        "quality": _first_number([
            _get(record, "quality", "score"),
            _get(record, "quality", "task_completion_score"),
            _get(record, "evaluation", "task_completion_score")
        ]),
        "latency_ms": _first_number([
            latency_from_elapsed,
            _get(record, "metrics", "latency_ms")
        ]),
        "memory_mb": _first_number([
            _get(record, "inference", "peak_sampled_process_ram_mb"),
            _get(record, "metrics", "memory_mb")
        ]),
        "tokens_per_second": _first_number([
            _get(record, "inference", "tokens_per_second")
        ]),
        "ttft_ms": _first_number([
            _get(record, "inference", "ttft_ms"),
            _get(record, "inference", "first_token_ms"),
            _get(record, "metrics", "ttft_ms")
        ]),
        "config_id": _identity(
            _get(record, "configuration", "name")
            or _get(record, "config_id")
        ),
        "workload_class": _identity(
            _get(record, "workload", "task_class")
            or _get(record, "workload_class")
        ),
        "sample_id": _identity(
            _get(record, "workload", "sample_id")
            or _get(record, "sample_id")
        ),
        "run_id": _identity(_get(record, "run_id"))
    }


def validate_measurement_record(
    record,
    allowed_execution_classes=(LOCAL_CPU_EXECUTION,)
):
    if not isinstance(record, dict):
        return ["Record is not a dictionary."]

    reasons = list(validate_execution_labels(record))

    execution_class = resolve_execution_class(record)
    if execution_class is None:
        reasons.append("Execution class is missing or conflicting.")
    elif execution_class not in allowed_execution_classes:
        reasons.append(
            "Execution class is not allowed: " + str(execution_class)
        )

    if resolve_measurement_status(record) != MEASURED:
        reasons.append("Measurement status is not MEASURED.")

    if not record.get("success"):
        reasons.append("Record success is not true.")

    if record.get("status") != _COMPLETED:
        reasons.append("Record status is not COMPLETED.")

    metrics = extract_metrics(record)
    for field, label in (
        ("quality", "Quality"),
        ("latency_ms", "Latency"),
        ("memory_mb", "Memory")
    ):
        value = metrics[field]
        if not _is_number(value) or value < 0:
            reasons.append(label + " metric is missing or invalid.")

    return list(dict.fromkeys(reasons))


def build_measured_dataset(
    records,
    allowed_execution_classes=(LOCAL_CPU_EXECUTION,)
):
    accepted_records = []
    rejected_records = []

    for record in records:
        reasons = validate_measurement_record(
            record,
            allowed_execution_classes
        )
        if reasons:
            rejected_records.append({
                "record": record,
                "reasons": reasons
            })
        else:
            accepted_records.append(record)

    return accepted_records, rejected_records


def _resolve_objectives(objectives):
    if objectives is None:
        return OBJECTIVES
    return tuple(objectives)


def _objective_field(objective):
    field = _OBJECTIVE_FIELDS.get(objective)
    if field is None:
        raise ParetoError("Unknown objective: " + str(objective))
    return field


def _objective_value(metrics, objective):
    if not isinstance(metrics, dict):
        return None
    value = metrics.get(_objective_field(objective))
    return value if _is_number(value) else None


def _direction(objective):
    direction = DIRECTIONS.get(objective)
    if direction not in ("maximize", "minimize"):
        raise ParetoError("Unknown objective direction: " + str(objective))
    return direction


def dominates(metrics_a, metrics_b, objectives=None):
    selected = _resolve_objectives(objectives)
    strictly_better = False

    for objective in selected:
        value_a = _objective_value(metrics_a, objective)
        value_b = _objective_value(metrics_b, objective)
        if value_a is None or value_b is None:
            return False

        direction = _direction(objective)
        if direction == "maximize":
            if value_a < value_b:
                return False
            if value_a > value_b:
                strictly_better = True
        else:
            if value_a > value_b:
                return False
            if value_a < value_b:
                strictly_better = True

    return strictly_better


def _measured_items(
    records,
    allowed_execution_classes=(LOCAL_CPU_EXECUTION,)
):
    accepted, _ = build_measured_dataset(
        records,
        allowed_execution_classes
    )
    return [
        (record, extract_metrics(record))
        for record in accepted
    ]


def pareto_frontier(
    records,
    objectives=None,
    allowed_execution_classes=(LOCAL_CPU_EXECUTION,)
):
    items = _measured_items(records, allowed_execution_classes)
    frontier = []

    for index, (record, metrics) in enumerate(items):
        dominated = False
        for other_index, (_, other_metrics) in enumerate(items):
            if other_index == index:
                continue
            if dominates(other_metrics, metrics, objectives):
                dominated = True
                break
        if not dominated:
            frontier.append(record)

    return frontier


def _normalized_items(items, objectives):
    result = []
    for _, metrics in items:
        result.append({
            objective: _objective_value(metrics, objective)
            for objective in objectives
        })

    normalized = []
    for objective in objectives:
        values = [
            item[objective]
            for item in result
            if _is_number(item[objective])
        ]
        if values:
            low = min(values)
            high = max(values)
        else:
            low = high = None

        for item in result:
            value = item[objective]
            if not _is_number(value) or low == high:
                item[objective] = 0.5
            else:
                item[objective] = (value - low) / (high - low)

    for item in result:
        normalized.append({
            objective: item[objective]
            for objective in objectives
        })

    return normalized


def knee_point(records, objectives=None):
    frontier = pareto_frontier(records, objectives)
    if not frontier:
        return None

    selected = _resolve_objectives(objectives)
    items = [
        (record, extract_metrics(record))
        for record in frontier
    ]
    normalized = _normalized_items(items, selected)

    best_record = None
    best_distance = None
    for (record, _), values in zip(items, normalized):
        distance = math.sqrt(sum(
            (values[objective] - (
                1.0 if _direction(objective) == "maximize" else 0.0
            )) ** 2
            for objective in selected
        ))
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_record = record

    return best_record


def _check_bound(name, value):
    if value is None:
        return
    if not _is_number(value):
        raise ParetoError(name + " must be a finite number.")


def filter_feasible(
    records,
    quality_floor=None,
    max_latency_ms=None,
    max_memory_mb=None
):
    _check_bound("quality_floor", quality_floor)
    _check_bound("max_latency_ms", max_latency_ms)
    _check_bound("max_memory_mb", max_memory_mb)

    feasible = []
    for record in records:
        metrics = extract_metrics(record)

        if quality_floor is not None:
            quality = metrics["quality"]
            if not _is_number(quality) or quality < quality_floor:
                continue

        if max_latency_ms is not None:
            latency = metrics["latency_ms"]
            if not _is_number(latency) or latency > max_latency_ms:
                continue

        if max_memory_mb is not None:
            memory = metrics["memory_mb"]
            if not _is_number(memory) or memory > max_memory_mb:
                continue

        feasible.append(record)

    return feasible


def quality_retention_percent(baseline_score, candidate_score):
    if not _is_number(baseline_score) or not _is_number(candidate_score):
        return None
    if baseline_score <= 0:
        return None
    return round(candidate_score / baseline_score * 100, 2)


def rank_configurations(records):
    items = _measured_items(records)
    remaining = list(range(len(items)))
    ranks = {}
    rank_value = 0

    while remaining:
        front = []
        for index in remaining:
            dominated = False
            for other_index in remaining:
                if other_index == index:
                    continue
                if dominates(items[other_index][1], items[index][1]):
                    dominated = True
                    break
            if not dominated:
                front.append(index)

        for index in front:
            ranks[index] = rank_value
        remaining = [index for index in remaining if index not in front]
        rank_value += 1

    ranked = []
    for index, (_, metrics) in enumerate(items):
        domination_count = sum(
            1
            for other_index, (_, other_metrics) in enumerate(items)
            if other_index != index
            and dominates(other_metrics, metrics)
        )
        ranked.append({
            "config_id": metrics["config_id"],
            "metrics": metrics,
            "front_rank": ranks[index],
            "domination_count": domination_count
        })

    ranked.sort(key=lambda item: (
        item["front_rank"],
        str(item["config_id"] if item["config_id"] is not None else "")
    ))
    return ranked


def select_pareto_configuration(
    records,
    objective_weights=None,
    quality_floor=None,
    max_latency_ms=None,
    max_memory_mb=None
):
    feasible = filter_feasible(
        records,
        quality_floor,
        max_latency_ms,
        max_memory_mb
    )
    items = _measured_items(feasible)
    if not items:
        return None

    if objective_weights is None:
        return knee_point(feasible)

    if not isinstance(objective_weights, dict):
        raise ParetoError("objective_weights must be a dictionary.")

    weights = {}
    for objective, weight in objective_weights.items():
        if objective not in OBJECTIVES:
            raise ParetoError("Unknown objective: " + str(objective))
        if not _is_number(weight) or weight < 0:
            raise ParetoError(
                "Weight for " + str(objective) + " must be non-negative."
            )
        weights[objective] = weight

    normalized = _normalized_items(
        items,
        OBJECTIVES
    )

    best_record = None
    best_score = None
    for (record, _), values in zip(items, normalized):
        score = sum(
            weight * (
                values[objective]
                if DIRECTIONS[objective] == "maximize"
                else 1.0 - values[objective]
            )
            for objective, weight in weights.items()
        )
        if best_score is None or score > best_score:
            best_score = score
            best_record = record

    return best_record
