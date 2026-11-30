from engine.evaluation.response_evaluator import QualityEvaluator


class WaqbQualityError(ValueError):
    pass


def evaluate_record_quality(samples, record):
    workload = record.get("workload") if isinstance(record, dict) else None
    sample_id = workload.get("sample_id") if isinstance(workload, dict) else None
    matched = None

    if sample_id is not None:
        for sample in samples:
            if sample.get("sample_id") == sample_id:
                matched = sample
                break

    if matched is None and isinstance(record, dict):
        prompt = record.get("prompt")
        for sample in samples:
            if sample.get("prompt") == prompt:
                matched = sample
                break

    if matched is None:
        raise WaqbQualityError("No WAQB sample matches the supplied record.")

    inference = record.get("inference") if isinstance(record, dict) else None
    output = inference.get("output") if isinstance(inference, dict) else None

    result = QualityEvaluator.evaluate_responses(
        [matched],
        {matched["sample_id"]: output}
    )

    return {
        "sample_id": matched["sample_id"],
        "task_class": matched.get("task_class"),
        "score": result["task_completion_score"],
        "evaluation": result
    }


def attach_quality_to_records(samples, records):
    attached = []

    for record in records:
        copied = dict(record) if isinstance(record, dict) else record

        try:
            quality = evaluate_record_quality(samples, record)
        except WaqbQualityError:
            attached.append(copied)
            continue

        copied["quality"] = {
            "score": quality["score"],
            "sample_id": quality["sample_id"],
            "task_class": quality["task_class"],
            "evaluation": quality["evaluation"]
        }
        attached.append(copied)

    return attached


def summarize_quality_by_class(records):
    groups = {}

    for record in records:
        quality = record.get("quality") if isinstance(record, dict) else None
        if not isinstance(quality, dict):
            continue

        score = quality.get("score")
        if not isinstance(score, (int, float)):
            continue

        task_class = quality.get("task_class")
        evaluation = quality.get("evaluation")
        missing = (
            evaluation.get("missing_response_count", 0)
            if isinstance(evaluation, dict)
            else 0
        )
        if not isinstance(missing, int):
            missing = 0

        group = groups.setdefault(task_class, {
            "count": 0,
            "total": 0.0,
            "min": score,
            "max": score,
            "missing_response_count": 0
        })
        group["count"] += 1
        group["total"] += score
        group["min"] = min(group["min"], score)
        group["max"] = max(group["max"], score)
        group["missing_response_count"] += missing

    return {
        task_class: {
            "count": group["count"],
            "mean": round(group["total"] / group["count"], 4),
            "min": group["min"],
            "max": group["max"],
            "missing_response_count": group["missing_response_count"]
        }
        for task_class, group in groups.items()
    }


def quality_retention_summary(baseline_score, candidate_score):
    comparison = QualityEvaluator.compare(
        {"task_completion_score": baseline_score},
        {"task_completion_score": candidate_score}
    )

    return {
        "baseline_score": comparison["baseline_task_completion_score"],
        "candidate_score": comparison["optimized_task_completion_score"],
        "quality_retention_percent": comparison["quality_retention_percent"],
        "quality_degradation_percentage_points": (
            comparison["quality_degradation_percentage_points"]
        )
    }
