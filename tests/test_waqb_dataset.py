import json
import re
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path

from engine.evaluation.response_evaluator import QualityEvaluator
from engine.evaluation.waqb_quality import (
    WaqbQualityError,
    attach_quality_to_records,
    evaluate_record_quality,
    quality_retention_summary,
    summarize_quality_by_class
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "experiments" / "waqb_evaluation_v1.jsonl"
TASK_CLASSES = (
    "short_factual",
    "instruction_following",
    "constraint_heavy",
    "long_context"
)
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


class TestWaqbDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = QualityEvaluator.load_dataset(DATASET_PATH)
        cls.raw_samples = [
            json.loads(line)
            for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.by_id = {
            sample["sample_id"]: sample
            for sample in cls.raw_samples
        }
        cls.responses = {
            sample["sample_id"]: sample["expected_answer"]
            for sample in cls.samples
        }

    def test_dataset_has_exact_composition_and_fields(self):
        self.assertEqual(len(self.samples), 24)
        self.assertEqual(
            len({sample["sample_id"] for sample in self.samples}),
            24
        )

        counts = Counter(
            sample["task_class"] for sample in self.raw_samples
        )
        for task_class in TASK_CLASSES:
            self.assertEqual(counts[task_class], 6)
        self.assertEqual(sum(counts.values()), 24)

        prefixes = {
            "short_factual": "waqb_sf",
            "instruction_following": "waqb_if",
            "constraint_heavy": "waqb_ch",
            "long_context": "waqb_lc"
        }

        for sample in self.raw_samples:
            for field in REQUIRED_FIELDS:
                self.assertIn(field, sample)
            self.assertEqual(sample["dataset_version"], "1.0")
            self.assertTrue(sample["prompt"].strip())
            self.assertTrue(sample["expected_answer"].strip())
            self.assertIsInstance(sample["required_terms"], list)
            self.assertIsInstance(sample["forbidden_terms"], list)
            terms = (
                sample["required_terms"] + sample["forbidden_terms"]
            )
            self.assertTrue(
                all(
                    isinstance(term, str) and term.strip()
                    for term in terms
                )
            )
            prefix = prefixes[sample["task_class"]]
            self.assertRegex(
                sample["sample_id"],
                re.escape(prefix) + r"_\d{3}$"
            )

        for task_class, prefix in prefixes.items():
            ids = sorted(
                sample["sample_id"]
                for sample in self.raw_samples
                if sample["task_class"] == task_class
            )
            self.assertEqual(
                ids,
                [f"{prefix}_{number:03d}" for number in range(1, 7)]
            )

        long_lengths = [
            len(sample["prompt"])
            for sample in self.raw_samples
            if sample["task_class"] == "long_context"
        ]
        self.assertTrue(
            all(900 <= length <= 1400 for length in long_lengths)
        )

    def test_perfect_outputs_produce_valid_scores(self):
        result = QualityEvaluator.evaluate_responses(
            self.samples,
            self.responses
        )
        self.assertEqual(result["sample_count"], 24)
        self.assertEqual(result["missing_response_count"], 0)
        self.assertEqual(result["exact_match_rate"], 1.0)
        self.assertEqual(result["required_term_coverage"], 1.0)
        self.assertEqual(result["forbidden_term_avoidance_rate"], 1.0)
        self.assertEqual(result["task_completion_score"], 1.0)

        for sample in self.samples:
            single = QualityEvaluator.evaluate_responses(
                [sample],
                self.responses
            )
            score = single["task_completion_score"]
            self.assertIsInstance(score, float)
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
            self.assertEqual(score, 1.0)

    def test_evaluate_record_quality_matches_by_id_then_prompt(self):
        sample = self.by_id["waqb_sf_002"]
        output = sample["expected_answer"]

        by_id_record = {
            "workload": {"sample_id": sample["sample_id"]},
            "prompt": "A prompt that does not match any sample.",
            "inference": {"output": output}
        }
        result = evaluate_record_quality(self.raw_samples, by_id_record)
        self.assertEqual(result["sample_id"], "waqb_sf_002")
        self.assertEqual(result["task_class"], "short_factual")
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["evaluation"]["sample_count"], 1)

        by_prompt_record = {
            "workload": {"sample_id": "waqb_sf_999"},
            "prompt": sample["prompt"],
            "inference": {"output": output}
        }
        result = evaluate_record_quality(self.raw_samples, by_prompt_record)
        self.assertEqual(result["sample_id"], "waqb_sf_002")
        self.assertEqual(result["score"], 1.0)

        with self.assertRaises(WaqbQualityError):
            evaluate_record_quality(
                self.raw_samples,
                {
                    "prompt": "Unknown prompt.",
                    "inference": {"output": output}
                }
            )

    def test_attach_quality_to_records_does_not_mutate_inputs(self):
        first = self.by_id["waqb_sf_001"]
        second = self.by_id["waqb_if_001"]
        records = [
            {
                "workload": {"sample_id": first["sample_id"]},
                "prompt": first["prompt"],
                "inference": {
                    "output": first["expected_answer"]
                }
            },
            {
                "prompt": second["prompt"],
                "inference": {
                    "output": second["expected_answer"]
                }
            },
            {
                "prompt": "Unknown prompt.",
                "inference": {"output": "anything"}
            }
        ]
        before = deepcopy(records)

        attached = attach_quality_to_records(self.raw_samples, records)

        self.assertEqual(records, before)
        self.assertEqual(len(attached), 3)
        self.assertIsNot(attached[0], records[0])
        self.assertNotIn("quality", records[0])
        self.assertEqual(
            set(attached[0]["quality"]),
            {"score", "sample_id", "task_class", "evaluation"}
        )
        self.assertEqual(
            attached[0]["quality"]["sample_id"],
            "waqb_sf_001"
        )
        self.assertEqual(
            attached[0]["quality"]["task_class"],
            "short_factual"
        )
        self.assertEqual(attached[0]["quality"]["score"], 1.0)
        self.assertEqual(
            attached[1]["quality"]["sample_id"],
            "waqb_if_001"
        )
        self.assertNotIn("quality", attached[2])
        self.assertEqual(attached[2], records[2])

    def test_summarize_quality_by_class(self):
        sample = self.by_id["waqb_sf_002"]
        instruction = self.by_id["waqb_if_001"]
        records = [
            {
                "prompt": sample["prompt"],
                "inference": {"output": "Mars"}
            },
            {
                "prompt": sample["prompt"],
                "inference": {"output": "Venus Earth"}
            },
            {
                "prompt": sample["prompt"],
                "inference": {"output": "   "}
            },
            {
                "prompt": instruction["prompt"],
                "inference": {"output": "alpha beta"}
            }
        ]

        attached = attach_quality_to_records(self.raw_samples, records)
        summary = summarize_quality_by_class(attached)

        self.assertEqual(
            set(summary),
            {"short_factual", "instruction_following"}
        )
        factual = summary["short_factual"]
        self.assertEqual(factual["count"], 3)
        self.assertEqual(factual["mean"], 0.4444)
        self.assertEqual(factual["min"], 0.0)
        self.assertEqual(factual["max"], 1.0)
        self.assertEqual(factual["missing_response_count"], 1)

        following = summary["instruction_following"]
        self.assertEqual(following["count"], 1)
        self.assertEqual(following["mean"], 1.0)
        self.assertEqual(following["min"], 1.0)
        self.assertEqual(following["max"], 1.0)
        self.assertEqual(following["missing_response_count"], 0)
        self.assertEqual(summarize_quality_by_class(records), {})

    def test_quality_retention_summary(self):
        result = quality_retention_summary(0.9, 0.72)
        self.assertEqual(result, {
            "baseline_score": 0.9,
            "candidate_score": 0.72,
            "quality_retention_percent": 80.0,
            "quality_degradation_percentage_points": 18.0
        })

        zero_baseline = quality_retention_summary(0.0, 0.5)
        self.assertEqual(zero_baseline["baseline_score"], 0.0)
        self.assertEqual(zero_baseline["candidate_score"], 0.5)
        self.assertIsNone(
            zero_baseline["quality_retention_percent"]
        )
        self.assertEqual(
            zero_baseline["quality_degradation_percentage_points"],
            -50.0
        )


if __name__ == "__main__":
    unittest.main()
