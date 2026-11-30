import tempfile
import unittest
from pathlib import Path

from engine.analysis.cohort import classify_cohort
from engine.evaluation.execution_labels import MOCKED, MOCK_TEST
from engine.experiments.waqb_report import WaqbReportGenerator
from engine.experiments.waqb_runner import (
    DeterministicMockInferenceEngine,
    MockPreflight,
    WaqbExperimentRunner,
    WaqbRunError
)
from engine.inference.benchmark_runner import BenchmarkRunner
from engine.inference.preflight import InferencePreflight


class BlockedPreflight:
    def check(self, model_path=None, expected_download_gb=0.0):
        return {
            "allowed": False,
            "status": "BLOCKED",
            "action": "BLOCK_INFERENCE",
            "available_ram_gb": 1.253,
            "required_available_ram_gb": 2.0,
            "reasons": ["Available RAM is below the 2.0 GB target."]
        }

    def get_memory_snapshot(self):
        return {
            "total_ram_gb": 8.0,
            "available_ram_gb": 1.253,
            "used_ram_gb": 6.747,
            "available_ram_percent": 15.66
        }


class TestWaqbIntegration(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.temporary_directory.name)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _mock_benchmark_runner(self):
        return BenchmarkRunner(
            preflight=MockPreflight(),
            inference_engine_factory=DeterministicMockInferenceEngine,
            output_dir=self.output_dir,
            evidence_label=MOCK_TEST,
            dataset_id="waqb_evaluation_v1",
            dataset_version="1.0"
        )

    def test_mock_experiment_produces_separate_evidence_and_reports(self):
        experiment = WaqbExperimentRunner(
            benchmark_runner=self._mock_benchmark_runner(),
            sample_limit=2,
            configuration_limit=2,
            repetitions=1,
            warmup_runs=1,
            ablations=("static_low_resource", "full_waqb_pi")
        ).run()

        self.assertEqual(experiment["status"], "COMPLETED_MOCK_TEST")
        self.assertTrue(experiment["success"])
        self.assertEqual(
            experiment["execution_class"],
            MOCK_TEST
        )

        exploration_records = experiment["exploration"]["records"]
        warmup_records = experiment["warmup_records"]
        ablation_records = (
            experiment["ablations"]["static_low_resource"]["records"]
            + experiment["ablations"]["full_waqb_pi"]["records"]
        )
        measured_records = exploration_records + ablation_records

        self.assertEqual(len(exploration_records), 4)
        self.assertEqual(len(warmup_records), 8)
        self.assertEqual(len(ablation_records), 4)
        self.assertTrue(all(
            record.get("measurement_status") == MOCKED
            for record in measured_records
        ))
        self.assertTrue(all(
            record["experiment"]["phase"] == "MEASURED"
            for record in measured_records
        ))
        self.assertTrue(all(
            record["experiment"]["phase"] == "WARMUP"
            for record in warmup_records
        ))
        self.assertEqual(
            classify_cohort(measured_records),
            MOCK_TEST
        )

        report = WaqbReportGenerator(
            output_dir=self.output_dir
        ).generate(experiment)

        self.assertEqual(report["evidence"]["claim_class"], MOCK_TEST)
        self.assertEqual(report["pareto_frontier"], [])
        self.assertEqual(report["evidence"]["measured_record_count"], 0)

        for path_value in report["outputs"].values():
            self.assertTrue(Path(path_value).is_file())

    def test_real_execution_requires_explicit_authorization(self):
        benchmark_runner = BenchmarkRunner(
            preflight=MockPreflight(),
            output_dir=self.output_dir,
            evidence_label="REAL_EXECUTION"
        )

        with self.assertRaises(WaqbRunError):
            WaqbExperimentRunner(
                benchmark_runner=benchmark_runner,
                sample_limit=1,
                configuration_limit=1
            )

    def test_blocked_real_preflight_records_no_trials(self):
        benchmark_runner = BenchmarkRunner(
            preflight=BlockedPreflight(),
            output_dir=self.output_dir,
            evidence_label="REAL_EXECUTION"
        )

        experiment = WaqbExperimentRunner(
            benchmark_runner=benchmark_runner,
            allow_real_inference=True,
            sample_limit=1,
            configuration_limit=1
        ).run()

        self.assertEqual(experiment["status"], "BLOCKED_BY_PREFLIGHT")
        self.assertIsNone(experiment["exploration"])
        self.assertEqual(experiment["ablations"], {})
        self.assertEqual(experiment["warmup_records"], [])
        self.assertFalse(experiment["success"])

        report = WaqbReportGenerator(
            output_dir=self.output_dir
        ).generate(experiment)
        self.assertTrue(Path(report["outputs"]["markdown"]).is_file())

    def test_default_preflight_remains_available(self):
        self.assertTrue(callable(InferencePreflight().check))


if __name__ == "__main__":
    unittest.main()
