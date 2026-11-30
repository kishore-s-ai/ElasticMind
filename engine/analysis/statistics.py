import math
import random


class StatisticsError(ValueError):
    pass


def _is_finite_number(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if not isinstance(value, float):
        return False
    return math.isfinite(value)


def _validate_values(values):
    if values is None:
        raise StatisticsError("Values must be an iterable of finite numbers.")

    try:
        cleaned = list(values)
    except TypeError as error:
        raise StatisticsError(
            "Values must be an iterable of finite numbers."
        ) from error

    for value in cleaned:
        if not _is_finite_number(value):
            raise StatisticsError(
                "Values must contain only finite non-boolean numbers."
            )

    return cleaned


def _validate_percentile(value):
    if not _is_finite_number(value) or not 0 <= value <= 100:
        raise StatisticsError("Percentile must be between 0 and 100.")


def percentile(values, percentile):
    _validate_percentile(percentile)
    cleaned = _validate_values(values)

    if not cleaned:
        return None

    ordered = sorted(cleaned)
    position = (len(ordered) - 1) * percentile / 100.0
    lower = int(math.floor(position))
    upper = int(math.ceil(position))

    if lower == upper:
        return float(ordered[lower])

    fraction = position - lower
    return float(
        ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
    )


def mean(values):
    cleaned = _validate_values(values)
    if not cleaned:
        return None
    return float(sum(cleaned) / len(cleaned))


def median(values):
    cleaned = _validate_values(values)
    if not cleaned:
        return None

    ordered = sorted(cleaned)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return float((ordered[middle - 1] + ordered[middle]) / 2)


def stdev(values, sample=True):
    cleaned = _validate_values(values)
    if not cleaned:
        return None
    if sample and len(cleaned) < 2:
        return None

    average = mean(cleaned)
    denominator = len(cleaned) - 1 if sample else len(cleaned)
    total = sum((value - average) ** 2 for value in cleaned)
    return math.sqrt(total / denominator)


def bootstrap_ci(values, samples=1000, confidence=0.95, seed=42):
    if isinstance(samples, bool) or not isinstance(samples, int):
        raise StatisticsError("Samples must be an integer of at least 10.")
    if samples < 10:
        raise StatisticsError("Samples must be an integer of at least 10.")

    if not _is_finite_number(confidence) or not 0 < confidence < 1:
        raise StatisticsError("Confidence must be between 0 and 1.")

    cleaned = _validate_values(values)
    if not cleaned:
        return None

    generator = random.Random(seed)
    size = len(cleaned)
    means = []

    for _ in range(samples):
        total = 0
        for _ in range(size):
            total += cleaned[generator.randrange(size)]
        means.append(total / size)

    alpha = (1.0 - confidence) / 2.0
    return (
        percentile(means, alpha * 100.0),
        percentile(means, (1.0 - alpha) * 100.0)
    )


def summarize_values(values):
    cleaned = _validate_values(values)
    if not cleaned:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "stdev": None,
            "min": None,
            "max": None,
            "p50": None,
            "p95": None,
            "bootstrap_ci_low": None,
            "bootstrap_ci_high": None
        }

    interval = bootstrap_ci(cleaned)
    return {
        "count": len(cleaned),
        "mean": mean(cleaned),
        "median": median(cleaned),
        "stdev": stdev(cleaned),
        "min": min(cleaned),
        "max": max(cleaned),
        "p50": percentile(cleaned, 50),
        "p95": percentile(cleaned, 95),
        "bootstrap_ci_low": interval[0],
        "bootstrap_ci_high": interval[1]
    }


def paired_effect_size(baseline_values, candidate_values):
    baseline = _validate_values(baseline_values)
    candidate = _validate_values(candidate_values)

    if len(baseline) != len(candidate):
        raise StatisticsError("Baseline and candidate must have equal length.")
    if len(baseline) < 2:
        return None

    differences = [
        candidate[index] - baseline[index]
        for index in range(len(baseline))
    ]
    spread = stdev(differences, sample=True)
    if not spread:
        return None
    return mean(differences) / spread


def summarize_named_metrics(metric_sets):
    if not isinstance(metric_sets, dict):
        raise StatisticsError("Metric sets must be a dictionary.")

    return {
        name: summarize_values(values)
        for name, values in metric_sets.items()
    }
