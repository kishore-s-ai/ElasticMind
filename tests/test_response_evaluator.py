import json
import tempfile
import unittest
from pathlib import Path

from engine.evaluation.response_evaluator import (
    EvaluationDatasetError,
    QualityEvaluator
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestQualityEvaluator(unittest.TestCase):
    def setUp(self):
        self.samples = [
            {
                "sample_id": "capital",
                "prompt": "Capital of France?",
                "required_terms": [],
                "forbidden_terms": [],
                "expected_answer": "Paris"
            },
            {
                "sample_id": "terms",
                "prompt": "Use memory and inference.",
                "required_terms": ["memory", "inference"],
                "forbidden_terms": [],
                "expected_answer": None
            },
            {
                "sample_id": "avoid",
                "prompt": "Name a fruit.",
                "required_terms": ["apple"],
                "forbidden_terms": ["banana"],
                "expected_answer": None
            }
        ]

    def test_normalizes_text(self):
        self.assertEqual(
            QualityEvaluator._normalize("  Paris. "),
            "paris"
        )

    def test_evaluates_responses_without_inventing_quality(self):
        responses = {
            "capital": "Paris.",
            "terms": "memory and inference",
            "avoid": "apple banana"
        }

        result = QualityEvaluator.evaluate_responses(
            self.samples,
            responses
        )

        self.assertEqual(result["sample_count"], 3)
        self.assertEqual(result["exact_match_rate"], 1.0)
        self.assertEqual(result["required_term_coverage"], 1.0)
        self.assertEqual(
            result["forbidden_term_avoidance_rate"],
            0.0
        )
        self.assertEqual(
            result["task_completion_score"],
            0.8333
        )
        self.assertIsNone(result["quality_retention_estimate"])

    def test_counts_missing_responses(self):
        result = QualityEvaluator.evaluate_responses(
            self.samples,
            {"capital": "Paris"}
        )

        self.assertEqual(result["missing_response_count"], 2)
        self.assertEqual(result["evaluated_sample_count"], 1)

    def test_compare_returns_measured_retention(self):
        baseline = {"task_completion_score": 0.9}
        optimized = {"task_completion_score": 0.72}

        result = QualityEvaluator.compare(baseline, optimized)

        self.assertEqual(
            result["quality_retention_percent"],
            80.0
        )
        self.assertEqual(
            result["quality_degradation_percentage_points"],
            18.0
        )
        self.assertEqual(
            result["measurement_type"],
            "dataset_based_comparison"
        )

    def test_loads_shipped_evaluation_set(self):
        dataset_path = (
            PROJECT_ROOT / "experiments" / "evaluation_set_v1.jsonl"
        )

        samples = QualityEvaluator.load_dataset(dataset_path)

        self.assertGreaterEqual(len(samples), 3)
        self.assertTrue(
            all("sample_id" in item for item in samples)
        )

    def test_duplicate_sample_id_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            line_one = {
                "sample_id": "same",
                "prompt": "One",
                "required_terms": ["one"],
                "expected_answer": None
            }
            line_two = {
                "sample_id": "same",
                "prompt": "Two",
                "required_terms": ["two"],
                "expected_answer": None
            }

            path.write_text(
                json.dumps(line_one) + "\n"
                + json.dumps(line_two) + "\n",
                encoding="utf-8"
            )

            with self.assertRaises(EvaluationDatasetError):
                QualityEvaluator.load_dataset(path)

    def test_missing_criteria_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.jsonl"
            path.write_text(
                json.dumps({
                    "sample_id": "empty",
                    "prompt": "Hello",
                    "required_terms": [],
                    "expected_answer": None
                }) + "\n",
                encoding="utf-8"
            )

            with self.assertRaises(EvaluationDatasetError):
                QualityEvaluator.load_dataset(path)


if __name__ == "__main__":
    unittest.main()
