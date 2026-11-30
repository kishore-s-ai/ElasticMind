import json
from pathlib import Path

from engine.workload.schema import WorkloadValidationError, normalize_workload


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "experiments" / "waqb_evaluation_v1.jsonl"

REQUIRED_FIELDS = (
    "sample_id",
    "task_class",
    "prompt",
    "expected_answer",
    "required_terms",
    "forbidden_terms",
    "difficulty",
    "context_kind",
    "dataset_version"
)


class WaqbDatasetError(ValueError):
    pass


def load_raw_dataset(path=None):
    dataset_path = Path(path) if path else DEFAULT_DATASET_PATH

    if not dataset_path.is_file():
        raise WaqbDatasetError(
            f"WAQB dataset not found: {dataset_path}"
        )

    samples = []
    seen_ids = set()

    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise WaqbDatasetError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error

            if not isinstance(item, dict):
                raise WaqbDatasetError(
                    f"Line {line_number} must contain a JSON object."
                )

            for field in REQUIRED_FIELDS:
                if field not in item:
                    raise WaqbDatasetError(
                        f"Line {line_number} is missing field {field}."
                    )

            sample_id = item["sample_id"]
            if sample_id in seen_ids:
                raise WaqbDatasetError(
                    f"Duplicate sample_id: {sample_id}"
                )

            workload = {
                "workload_id": sample_id,
                "prompt": item["prompt"],
                "task_class": item["task_class"],
                "required_terms": item["required_terms"],
                "forbidden_terms": item["forbidden_terms"],
                "latency_budget_ms": item.get("latency_budget_ms"),
                "max_output_tokens": item.get("max_output_tokens")
            }

            try:
                normalize_workload(workload)
            except WorkloadValidationError as error:
                raise WaqbDatasetError(
                    f"Invalid workload on line {line_number}: {error}"
                ) from error

            seen_ids.add(sample_id)
            samples.append(dict(item))

    if not samples:
        raise WaqbDatasetError("Dataset contains no samples.")

    return samples


def validate_dataset(samples):
    reasons = []

    if not isinstance(samples, (list, tuple)) or not samples:
        return ["Dataset must be a non-empty list."]

    seen_ids = set()
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            reasons.append(f"Sample {index} is not a dictionary.")
            continue

        for field in REQUIRED_FIELDS:
            if field not in sample:
                reasons.append(
                    f"Sample {index} is missing field {field}."
                )

        sample_id = sample.get("sample_id")
        if sample_id in seen_ids:
            reasons.append(f"Duplicate sample_id: {sample_id}")
        seen_ids.add(sample_id)

        try:
            normalize_workload({
                "workload_id": sample.get("sample_id"),
                "prompt": sample.get("prompt"),
                "task_class": sample.get("task_class"),
                "required_terms": sample.get("required_terms", []),
                "forbidden_terms": sample.get("forbidden_terms", [])
            })
        except WorkloadValidationError as error:
            reasons.append(str(error))

    return reasons


def dataset_summary(samples):
    counts = {}
    difficulties = {}

    for sample in samples:
        task_class = sample.get("task_class")
        difficulty = sample.get("difficulty")
        counts[task_class] = counts.get(task_class, 0) + 1
        difficulties[difficulty] = difficulties.get(difficulty, 0) + 1

    return {
        "sample_count": len(samples),
        "dataset_version": (
            samples[0].get("dataset_version") if samples else None
        ),
        "task_class_counts": dict(sorted(counts.items())),
        "difficulty_counts": dict(sorted(difficulties.items())),
        "sample_ids": [sample.get("sample_id") for sample in samples]
    }
