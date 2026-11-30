import json
import tempfile
import unittest
from pathlib import Path

from engine.evaluation.execution_labels import (
    CLOUD_EXECUTION,
    LOCAL_CPU_EXECUTION
)
from engine.inference.experiment_comparison import ExperimentComparator
from engine.inference.experiment_configs import experiment_pair


def make_record(name, context_size=512, evidence_label="MOCK_TEST"):
    pair = experiment_pair()
    settings = dict(pair["baseline"]["generation_settings"])
    settings["context_size"] = context_size

    return {
        "schema_version": "1.0",
        "run_id": f"run_{name}",
        "status": "COMPLETED",
        "success": True,
        "configuration": {
            "name": name,
            "backend": "CPU",
            "generation_settings": settings
        },
        "model": {
            "path": "models/demo.gguf"
        },
        "prompt": "Hello",
        "evidence_label": evidence_label,
        "measurement_status": "MOCKED",
        "claim_label": "MOCK_TEST_RESULT",
        "measurement_labels": [
            "MOCK_TEST_RESULT",
            "NOT_MEASURED"
        ],
        "inference": {
            "success": True,
            "output": "Hi",
            "elapsed_seconds": 2.0,
            "generated_tokens": 4,
            "tokens_per_second": 20.0,
            "peak_sampled_process_ram_mb": 300.0,
            "runtime": {
                "measurement_type": "stub_runtime_monitor",
                "cpu_usage_percent_average": 10.0,
                "available_ram_gb_minimum": 1.2,
                "used_ram_gb_maximum": 5.8
            }
        }
    }


class TestExperimentComparator(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_valid_pair_produces_measured_comparison_report(self):
        comparator = ExperimentComparator(self.output_dir)
        baseline = make_record("baseline_cpu")
        optimized = make_record("optimized_cpu_candidate")
        optimized["inference"]["elapsed_seconds"] = 1.5
        optimized["inference"]["tokens_per_second"] = 30.0

        report = comparator.compare(baseline, optimized)

        self.assertTrue(report["success"])
        self.assertEqual(report["status"], "COMPARISON_COMPLETED")
        self.assertEqual(report["evidence_label"], "MOCK_TEST")
        self.assertEqual(
            report["claim_label"],
            "MOCK_TEST_COMPARISON"
        )
        self.assertEqual(
            report["metrics"]["latency_change_percent"],
            -25.0
        )
        self.assertEqual(
            report["metrics"]["throughput_change_percent"],
            50.0
        )
        self.assertTrue(report["same_model"])
        self.assertTrue(report["same_prompt"])
        self.assertTrue(report["same_generation_settings"])

        saved = json.loads(
            Path(report["saved_path"]).read_text(encoding="utf-8")
        )
        self.assertEqual(saved["comparison_id"], report["comparison_id"])

    def test_mismatched_generation_settings_invalidate_comparison(self):
        comparator = ExperimentComparator(self.output_dir)
        baseline = make_record("baseline_cpu", context_size=512)
        optimized = make_record("optimized_cpu_candidate", context_size=256)

        report = comparator.compare(baseline, optimized)

        self.assertFalse(report["success"])
        self.assertEqual(report["status"], "INVALID_COMPARISON")
        self.assertTrue(any(
            "Generation setting context_size" in reason
            for reason in report["validation"]["reasons"]
        ))

    def test_failed_run_invalidates_comparison(self):
        comparator = ExperimentComparator(self.output_dir)
        baseline = make_record("baseline_cpu")
        optimized = make_record("optimized_cpu_candidate")
        optimized["success"] = False
        optimized["status"] = "FAILED"

        report = comparator.compare(baseline, optimized)

        self.assertFalse(report["success"])
        self.assertEqual(report["status"], "INVALID_COMPARISON")
        self.assertTrue(any(
            "optimized record is not a completed run"
            in reason
            for reason in report["validation"]["reasons"]
        ))

    def test_local_and_cloud_records_cannot_be_compared(self):
        comparator = ExperimentComparator(self.output_dir)
        baseline = make_record(
            "baseline_cpu",
            evidence_label="REAL_EXECUTION"
        )
        baseline["execution_class"] = LOCAL_CPU_EXECUTION

        optimized = make_record(
            "cloud_run",
            evidence_label=CLOUD_EXECUTION
        )
        optimized["execution_class"] = CLOUD_EXECUTION
        optimized["configuration"]["backend"] = "CLOUD"

        report = comparator.compare(baseline, optimized)

        self.assertFalse(report["success"])
        self.assertEqual(report["status"], "INVALID_COMPARISON")
        self.assertTrue(any(
            "Execution classes are not identical" in reason
            for reason in report["validation"]["reasons"]
        ))


if __name__ == "__main__":
    unittest.main()
