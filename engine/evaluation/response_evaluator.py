import json
import re
from pathlib import Path


class EvaluationDatasetError(ValueError):
    pass


class QualityEvaluator:
    @staticmethod
    def _normalize(text):
        text = str(text).lower().strip()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    @classmethod
    def load_dataset(cls, path):
        dataset_path = Path(path)

        if not dataset_path.is_file():
            raise EvaluationDatasetError(
                f"Evaluation dataset not found: {dataset_path}"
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
                    raise EvaluationDatasetError(
                        f"Invalid JSON on line {line_number}: {error}"
                    ) from error

                if not isinstance(item, dict):
                    raise EvaluationDatasetError(
                        f"Line {line_number} must contain a JSON object."
                    )

                sample_id = item.get("sample_id")
                prompt = item.get("prompt")
                required_terms = item.get("required_terms", [])
                forbidden_terms = item.get("forbidden_terms", [])
                expected_answer = item.get("expected_answer")

                if (
                    not isinstance(sample_id, str)
                    or not sample_id.strip()
                ):
                    raise EvaluationDatasetError(
                        f"Line {line_number} has no valid sample_id."
                    )

                if sample_id in seen_ids:
                    raise EvaluationDatasetError(
                        f"Duplicate sample_id: {sample_id}"
                    )

                if (
                    not isinstance(prompt, str)
                    or not prompt.strip()
                ):
                    raise EvaluationDatasetError(
                        f"Line {line_number} has no valid prompt."
                    )

                if not isinstance(required_terms, list):
                    raise EvaluationDatasetError(
                        f"Line {line_number} required_terms must be a list."
                    )

                if not isinstance(forbidden_terms, list):
                    raise EvaluationDatasetError(
                        f"Line {line_number} forbidden_terms must be a list."
                    )

                if any(
                    not isinstance(term, str)
                    for term in required_terms + forbidden_terms
                ):
                    raise EvaluationDatasetError(
                        f"Line {line_number} terms must be strings."
                    )

                if (
                    expected_answer is not None
                    and not isinstance(expected_answer, str)
                ):
                    raise EvaluationDatasetError(
                        f"Line {line_number} expected_answer "
                        "must be a string or null."
                    )

                criteria_count = (
                    (1 if expected_answer else 0)
                    + len(required_terms)
                    + len(forbidden_terms)
                )

                if criteria_count == 0:
                    raise EvaluationDatasetError(
                        f"Line {line_number} has no evaluation criteria."
                    )

                seen_ids.add(sample_id)
                samples.append({
                    "sample_id": sample_id,
                    "prompt": prompt,
                    "required_terms": required_terms,
                    "forbidden_terms": forbidden_terms,
                    "expected_answer": expected_answer
                })

        if not samples:
            raise EvaluationDatasetError("Dataset contains no samples.")

        return samples

    @classmethod
    def evaluate_responses(cls, samples, responses):
        if not isinstance(responses, dict):
            raise ValueError("responses must be a dictionary.")

        if not isinstance(samples, list):
            raise ValueError("samples must be a list or loaded dataset.")

        exact_scores = []
        required_scores = []
        forbidden_scores = []
        per_sample_scores = []
        missing_responses = []

        for sample in samples:
            sample_id = sample["sample_id"]
            response = responses.get(sample_id)

            if not isinstance(response, str) or not response.strip():
                missing_responses.append(sample_id)
                response = ""

            criteria = []
            normalized_response = cls._normalize(response)

            if sample.get("expected_answer"):
                expected = cls._normalize(sample["expected_answer"])
                exact_score = 1.0 if normalized_response == expected else 0.0
                exact_scores.append(exact_score)
                criteria.append(exact_score)

            required_terms = sample.get("required_terms", [])
            if required_terms:
                hits = sum(
                    1.0
                    for term in required_terms
                    if cls._normalize(term) in normalized_response
                )
                term_score = hits / len(required_terms)
                required_scores.append(term_score)
                criteria.append(term_score)

            forbidden_terms = sample.get("forbidden_terms", [])
            if forbidden_terms:
                violations = sum(
                    1.0
                    for term in forbidden_terms
                    if cls._normalize(term) in normalized_response
                )
                violation_rate = violations / len(forbidden_terms)
                forbidden_scores.append(1.0 - violation_rate)
                criteria.append(1.0 - violation_rate)

            per_sample_scores.append(
                sum(criteria) / len(criteria)
            )

        sample_count = len(samples)

        def average(values):
            if not values:
                return None
            return round(sum(values) / len(values), 4)

        task_score = average(per_sample_scores)

        return {
            "sample_count": sample_count,
            "evaluated_sample_count": (
                sample_count - len(missing_responses)
            ),
            "missing_response_count": len(missing_responses),
            "missing_sample_ids": missing_responses,
            "exact_match_rate": average(exact_scores),
            "required_term_coverage": average(required_scores),
            "forbidden_term_avoidance_rate": average(forbidden_scores),
            "task_completion_score": task_score,
            "measurement_type": "dataset_based_response_evaluation",
            "quality_retention_estimate": None,
            "notes": [
                "Scores are measured only on the supplied responses.",
                "This is not a claim of general model intelligence.",
                "Exact match uses lowercase alphanumeric normalization."
            ]
        }

    @classmethod
    def evaluate_records(cls, samples, records):
        if not isinstance(samples, list):
            raise ValueError("samples must be a list or loaded dataset.")

        if not isinstance(records, (list, tuple)):
            raise ValueError("records must be a list.")

        responses = {}

        for sample in samples:
            sample_id = sample["sample_id"]
            prompt = sample["prompt"]

            for record in records:
                if not isinstance(record, dict):
                    continue

                if record.get("prompt") != prompt:
                    continue

                inference = record.get("inference")
                if not isinstance(inference, dict):
                    continue

                output = inference.get("output")
                if isinstance(output, str) and output.strip():
                    responses[sample_id] = output
                    break

        return cls.evaluate_responses(samples, responses)

    @staticmethod
    def compare(baseline_metrics, optimized_metrics):
        baseline_score = baseline_metrics.get("task_completion_score")
        optimized_score = optimized_metrics.get("task_completion_score")

        if (
            not isinstance(baseline_score, (int, float))
            or not isinstance(optimized_score, (int, float))
        ):
            raise ValueError(
                "Both metric sets must include task_completion_score."
            )

        if baseline_score <= 0:
            retention_percent = None
        else:
            retention_percent = round(
                optimized_score / baseline_score * 100,
                2
            )

        degradation_points = round(
            (baseline_score - optimized_score) * 100,
            2
        )

        return {
            "baseline_task_completion_score": baseline_score,
            "optimized_task_completion_score": optimized_score,
            "quality_retention_percent": retention_percent,
            "quality_degradation_percentage_points": degradation_points,
            "measurement_type": "dataset_based_comparison",
            "claim_limit": (
                "Applies only to the supplied dataset and responses."
            )
        }
