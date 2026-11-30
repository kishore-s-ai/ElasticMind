import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from engine.cloud.cloud_experiment_adapter import CloudExperimentAdapter
from engine.evaluation.execution_labels import (
    ESTIMATED_RESULT,
    LOCAL_CPU_EXECUTION,
    MOCK_TEST,
    resolve_execution_class,
    validate_execution_labels
)
from engine.experiments.provenance import ExperimentProvenanceBuilder
from engine.experiments.reproducibility import ReproducibilityValidator
from engine.inference.benchmark_runner import BenchmarkRunner
from engine.inference.experiment_configs import experiment_pair
from engine.scheduler.inference_controller import AdaptiveInferenceController


class AllowedPreflight:
    def check(self, model_path=None, expected_download_gb=0.0):
        return {
            "allowed": True,
            "status": "READY",
            "action": "ALLOW_INFERENCE",
            "reasons": [],
            "model_file": None,
            "expected_download_gb": expected_download_gb,
            "memory": {
                "available_ram_gb": 3.0,
                "measurement_type": "stub_snapshot"
            }
        }

    def get_memory_snapshot(self):
        return {
            "available_ram_gb": 3.0,
            "measurement_type": "stub_snapshot"
        }


class BlockedPreflight(AllowedPreflight):
    def check(self, model_path=None, expected_download_gb=0.0):
        result = super().check(model_path, expected_download_gb)
        result.update({
            "allowed": False,
            "status": "BLOCKED",
            "action": "BLOCK_INFERENCE",
            "reasons": ["Available RAM is below the 2.0 GB target."]
        })
        return result


class FakeEngine:
    def __init__(self, model_path):
        self.model_path = model_path
        self.calls = []

    def run(self, **kwargs):
        self.calls.append(kwargs)

        return {
            "success": True,
            "backend": "CPU",
            "output": "Paris",
            "elapsed_seconds": 1.0,
            "generated_tokens": 1,
            "tokens_per_second": 1.0,
            "peak_sampled_process_ram_mb": 100.0,
            "runtime": {
                "measurement_type": "stub_runtime_monitor",
                "cpu_usage_percent_average": 5.0,
                "available_ram_gb_minimum": 1.5,
                "used_ram_gb_maximum": 5.0
            }
        }


class TestStep8Integration(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_runner(self, preflight=None, factory=FakeEngine):
        return BenchmarkRunner(
            preflight=preflight or AllowedPreflight(),
            inference_engine_factory=factory,
            output_dir=self.output_dir,
            evidence_label=MOCK_TEST
        )

    def test_conflicting_execution_labels_resolve_to_none(self):
        resolved = resolve_execution_class({
            "execution_class": LOCAL_CPU_EXECUTION,
            "evidence_label": MOCK_TEST
        })

        self.assertIsNone(resolved)

    def test_mock_benchmark_record_has_no_measured_labels(self):
        runner = self.create_runner()

        record = runner.run(
            model_path="models/demo.gguf",
            prompt="What is the capital of France?",
            config_name="mock_baseline"
        )

        self.assertEqual(record["execution_class"], MOCK_TEST)
        self.assertEqual(record["evidence_label"], MOCK_TEST)
        self.assertEqual(record["measurement_status"], "MOCKED")
        self.assertEqual(record["claim_label"], "MOCK_TEST_RESULT")
        self.assertEqual(validate_execution_labels(record), [])
        self.assertFalse(any(
            label.startswith("MEASURED")
            for label in record["measurement_labels"]
        ))
        self.assertEqual(
            record["provenance"]["execution_class"],
            MOCK_TEST
        )

        saved = json.loads(
            Path(record["saved_path"]).read_text(encoding="utf-8")
        )
        self.assertEqual(saved["claim_label"], "MOCK_TEST_RESULT")

    def test_blocked_benchmark_record_is_not_execution_evidence(self):
        created = []

        def factory(model_path):
            created.append(model_path)
            return FakeEngine(model_path)

        runner = self.create_runner(
            preflight=BlockedPreflight(),
            factory=factory
        )

        record = runner.run(
            model_path="models/demo.gguf",
            prompt="Hello",
            config_name="blocked"
        )

        self.assertEqual(record["status"], "BLOCKED_BY_PREFLIGHT")
        self.assertEqual(record["execution_class"], ESTIMATED_RESULT)
        self.assertEqual(
            record["evidence_label"],
            "BLOCKED_BY_PREFLIGHT"
        )
        self.assertEqual(record["measurement_status"], "BLOCKED")
        self.assertEqual(validate_execution_labels(record), [])
        self.assertEqual(created, [])

    def test_scheduler_plan_threads_override_runtime_settings(self):
        instances = []

        def factory(model_path):
            engine = FakeEngine(model_path)
            instances.append(engine)
            return engine

        runner = self.create_runner(factory=factory)

        record = runner.run(
            model_path="models/demo.gguf",
            prompt="Hello",
            config_name="planned",
            threads=2,
            runtime_settings={
                "threads": 2,
                "n_gpu_layers": 0
            },
            execution_plan={
                "success": True,
                "backend": "CPU",
                "cpu_threads": 3,
                "gpu_offload": False
            }
        )

        self.assertTrue(record["success"])
        self.assertEqual(instances[0].calls[0]["threads"], 3)
        self.assertEqual(instances[0].calls[0]["n_gpu_layers"], 0)
        self.assertEqual(
            record["configuration"]["runtime_settings"]["threads"],
            3
        )

    def test_pair_report_evaluation_and_provenance_are_integrated(self):
        runner = self.create_runner()
        samples = [{
            "sample_id": "capital_france",
            "prompt": "What is the capital of France?",
            "required_terms": ["Paris"],
            "forbidden_terms": ["London"],
            "expected_answer": "Paris"
        }]

        report = runner.run_experiment_pair(
            model_path="models/demo.gguf",
            prompts=["What is the capital of France?"],
            pair=experiment_pair(),
            evaluation_samples=samples
        )

        self.assertTrue(report["success"])
        self.assertEqual(report["claim_label"], "MOCK_TEST_RESULT")
        self.assertIsNotNone(report["quality_evaluation"])
        quality_comparison = report["quality_evaluation"]["comparison"]

        self.assertEqual(
            quality_comparison["claim_label"],
            "MOCK_TEST_QUALITY_EVALUATION"
        )
        self.assertEqual(
            quality_comparison["quality_retention_percent"],
            100.0
        )
        self.assertEqual(
            report["comparisons"][0]["claim_label"],
            "MOCK_TEST_COMPARISON"
        )
        reproducibility_report = report["comparisons"][0][
            "reproducibility_report"
        ]
        self.assertIsNotNone(reproducibility_report)
        self.assertTrue(reproducibility_report["success"])
        self.assertTrue(Path(report["saved_path"]).is_file())

    def test_controller_blocks_before_planning_on_preflight_failure(self):
        quality_controller = MagicMock()
        memory_manager = MagicMock()
        execution_scheduler = MagicMock()
        created = []

        def factory(model_path):
            created.append(model_path)
            return FakeEngine(model_path)

        controller = AdaptiveInferenceController(
            quality_controller=quality_controller,
            memory_manager=memory_manager,
            execution_scheduler=execution_scheduler,
            inference_engine_factory=factory,
            evidence_label=MOCK_TEST,
            preflight=BlockedPreflight()
        )

        result = controller.execute_inference(
            task_id="blocked_task",
            configurations=[],
            model_path="models/demo.gguf",
            prompt="Hello"
        )

        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "BLOCKED_BY_PREFLIGHT")
        self.assertEqual(result["execution_class"], ESTIMATED_RESULT)
        self.assertEqual(result["measurement_status"], "BLOCKED")
        self.assertEqual(validate_execution_labels(result), [])
        self.assertEqual(created, [])
        quality_controller.select.assert_not_called()
        memory_manager.allocate.assert_not_called()
        memory_manager.release.assert_not_called()
        execution_scheduler.create_execution_plan.assert_not_called()

    def test_controller_uses_plan_threads_and_builds_provenance(self):
        quality_controller = MagicMock()
        memory_manager = MagicMock()
        execution_scheduler = MagicMock()
        instances = []

        quality_controller.select.return_value = {
            "selected_configuration": {
                "name": "Planned Profile",
                "estimated_required_memory_gb": 0.33,
                "quality_retention_estimate": 92
            },
            "status": "QUALITY BUDGET SATISFIED"
        }
        memory_manager.get_memory_snapshot.return_value = {
            "available_ram_gb": 3.0
        }
        memory_manager.allocate.return_value = {
            "success": True,
            "allocated_gb": 0.33
        }
        memory_manager.release.return_value = {
            "success": True
        }
        execution_scheduler.create_execution_plan.return_value = {
            "success": True,
            "backend": "CPU",
            "cpu_threads": 4,
            "gpu_offload": False
        }

        def factory(model_path):
            engine = FakeEngine(model_path)
            instances.append(engine)
            return engine

        controller = AdaptiveInferenceController(
            quality_controller=quality_controller,
            memory_manager=memory_manager,
            execution_scheduler=execution_scheduler,
            inference_engine_factory=factory,
            evidence_label=MOCK_TEST,
            preflight=AllowedPreflight()
        )

        result = controller.execute_inference(
            task_id="planned_task",
            configurations=[],
            model_path="models/demo.gguf",
            prompt="Hello",
            threads=2
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["status"], "INFERENCE_COMPLETED")
        self.assertEqual(instances[0].calls[0]["threads"], 4)
        self.assertEqual(result["claim_label"], "MOCK_TEST_RESULT")
        self.assertEqual(result["measurement_status"], "MOCKED")
        self.assertIsNotNone(result["provenance"])
        self.assertEqual(validate_execution_labels(result), [])

    def test_reproducibility_rejects_conflicting_top_level_labels(self):
        builder = ExperimentProvenanceBuilder()
        validator = ReproducibilityValidator()
        provenance = builder.build(
            execution_class=LOCAL_CPU_EXECUTION,
            measurement_status="MEASURED",
            result_source="unit_test",
            model_name="demo.gguf",
            model_format="GGUF",
            configuration={
                "name": "baseline",
                "generation_settings": {
                    "context_size": 512
                }
            },
            environment={"backend": "CPU"},
            dataset_id="evaluation_set_v1",
            dataset_version="1.0"
        )
        manifest = {
            "status": "COMPLETED",
            "provenance": provenance,
            "evidence_label": MOCK_TEST
        }

        validation = validator.validate_manifest(manifest)

        self.assertFalse(validation["valid"])
        self.assertTrue(any(
            "label conflict" in reason
            for reason in validation["reasons"]
        ))

    def test_cloud_estimated_result_has_consistent_claim_label(self):
        adapter = CloudExperimentAdapter(provider="colab")

        result = adapter.normalize_result({
            "success": True,
            "prompt": "Hello",
            "model_path": "cloud/models/demo.gguf",
            "output": "Hi",
            "elapsed_seconds": 1.0,
            "generated_tokens": 1,
            "tokens_per_second": 1.0
        })

        self.assertEqual(result["measurement_status"], "ESTIMATED")
        self.assertEqual(result["claim_label"], ESTIMATED_RESULT)
        self.assertEqual(validate_execution_labels(result), [])


if __name__ == "__main__":
    unittest.main()
