
import unittest
from unittest.mock import MagicMock

from engine.scheduler.inference_controller import (
    AdaptiveInferenceController
)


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


class MockInferenceEngine:
    def __init__(self, model_path, behavior="success"):
        self.model_path = model_path
        self.behavior = behavior
        self.calls = []

    def run(self, **kwargs):
        self.calls.append(kwargs)

        if self.behavior == "timeout":
            raise TimeoutError("mock timeout")

        if self.behavior == "failure":
            raise RuntimeError("mock inference failure")

        return {
            "success": True,
            "backend": "CPU",
            "output": "mock output",
            "elapsed_seconds": 1.0,
            "generated_tokens": 2,
            "tokens_per_second": 2.0,
            "peak_sampled_process_ram_mb": 100.0,
            "runtime": {
                "measurement_type": "mock_runtime_monitor",
                "cpu_usage_percent_average": 5.0,
                "available_ram_gb_minimum": 1.5,
                "used_ram_gb_maximum": 5.0
            }
        }


class TestAdaptiveInferenceController(unittest.TestCase):

    def setUp(self):
        self.quality_controller = MagicMock()
        self.memory_manager = MagicMock()
        self.execution_scheduler = MagicMock()

        self.controller = AdaptiveInferenceController(
            quality_controller=self.quality_controller,
            memory_manager=self.memory_manager,
            execution_scheduler=self.execution_scheduler,
            preflight=AllowedPreflight()
        )

        self.selected_config = {
            "name": "Balanced Profile",
            "estimated_required_memory_gb": 0.33,
            "quality_retention_estimate": 92
        }

        self.execution_plan = {
            "success": True,
            "backend": "CPU",
            "cpu_threads": 4,
            "gpu_offload": False,
            "batch_size": 1,
            "estimate_only": True
        }

        self.memory_manager.get_memory_snapshot.return_value = {
            "available_ram_gb": 2.0
        }

        self.execution_scheduler.create_execution_plan.return_value = (
            self.execution_plan
        )

    def configure_successful_plan(self):
        self.quality_controller.select.return_value = {
            "selected_configuration": self.selected_config,
            "status": "QUALITY BUDGET SATISFIED"
        }
        self.memory_manager.allocate.return_value = {
            "success": True,
            "task": "task_integration",
            "allocated_gb": 0.33
        }
        self.memory_manager.release.return_value = {
            "success": True,
            "task": "task_integration",
            "released_gb": 0.33
        }

    def test_successful_inference_approval(self):
        self.quality_controller.select.return_value = {
            "selected_configuration": self.selected_config,
            "status": "QUALITY BUDGET SATISFIED"
        }

        self.memory_manager.allocate.return_value = {
            "success": True,
            "task": "task_001",
            "allocated_gb": 0.33
        }

        result = self.controller.start_inference(
            "task_001", [], 90
        )

        self.assertTrue(result["success"])
        self.assertEqual(
            result["selected_configuration"],
            "Balanced Profile"
        )
        self.assertEqual(result["quality_estimate"], 92)
        self.assertEqual(result["execution_plan"], self.execution_plan)
        self.memory_manager.allocate.assert_called_once()

    def test_rejects_when_no_configuration_is_selected(self):
        self.quality_controller.select.return_value = {
            "selected_configuration": None,
            "status": "NO FEASIBLE CONFIGURATION"
        }

        result = self.controller.start_inference(
            "task_002", [], 90
        )

        self.assertFalse(result["success"])
        self.assertIsNone(result["selected_configuration"])
        self.memory_manager.allocate.assert_not_called()
        self.execution_scheduler.create_execution_plan.assert_not_called()

    def test_rejects_when_memory_allocation_fails(self):
        self.quality_controller.select.return_value = {
            "selected_configuration": self.selected_config,
            "status": "QUALITY BUDGET SATISFIED"
        }

        self.memory_manager.allocate.return_value = {
            "success": False,
            "reason": "Insufficient memory"
        }

        result = self.controller.start_inference(
            "task_003", [], 90
        )

        self.assertFalse(result["success"])
        self.assertEqual(
            result["selected_configuration"],
            "Balanced Profile"
        )
        self.assertEqual(result["reason"], "Insufficient memory")

    def test_rejects_when_execution_plan_fails(self):
        self.quality_controller.select.return_value = {
            "selected_configuration": self.selected_config,
            "status": "QUALITY BUDGET SATISFIED"
        }
        self.memory_manager.allocate.return_value = {
            "success": True,
            "task": "task_005",
            "allocated_gb": 0.33
        }
        self.memory_manager.release.return_value = {
            "success": True,
            "task": "task_005",
            "released_gb": 0.33
        }

        self.execution_scheduler.create_execution_plan.return_value = {
            "success": False,
            "reason": "INSUFFICIENT MEMORY FOR EXECUTION",
            "backend": None
        }

        result = self.controller.start_inference(
            "task_005", [], 90
        )

        self.assertFalse(result["success"])
        self.assertEqual(
            result["reason"],
            "INSUFFICIENT MEMORY FOR EXECUTION"
        )
        self.memory_manager.allocate.assert_called_once()
        self.memory_manager.release.assert_called_once_with(
            "task_005"
        )

    def test_execution_scheduler_receives_selected_memory(self):
        self.quality_controller.select.return_value = {
            "selected_configuration": self.selected_config,
            "status": "QUALITY BUDGET SATISFIED"
        }

        self.memory_manager.allocate.return_value = {
            "success": True,
            "task": "task_006",
            "allocated_gb": 0.33
        }

        self.controller.start_inference(
            "task_006", [], 90
        )

        args = self.execution_scheduler.create_execution_plan.call_args

        self.assertEqual(
            args.kwargs["estimated_required_memory_gb"],
            0.33
        )

    def test_rejects_empty_task_id(self):
        with self.assertRaises(ValueError):
            self.controller.start_inference("", [], 90)

    def test_rejects_invalid_task_id(self):
        with self.assertRaises(ValueError):
            self.controller.start_inference(None, [], 90)

    def test_successful_task_completion(self):
        self.memory_manager.release.return_value = {
            "success": True,
            "task": "task_004",
            "released_gb": 0.33
        }

        result = self.controller.finish_inference("task_004")

        self.assertTrue(result["success"])
        self.assertEqual(result["status"], "TASK FINISHED")
        self.memory_manager.release.assert_called_once_with(
            "task_004"
        )

    def test_handles_missing_task_on_completion(self):
        self.memory_manager.release.return_value = {
            "success": False,
            "reason": "Task not found"
        }

        result = self.controller.finish_inference("unknown_task")

        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "TASK NOT FOUND")

    def test_execute_inference_uses_injected_engine_as_mock_test(self):
        self.configure_successful_plan()
        created = []

        def factory(model_path):
            engine = MockInferenceEngine(model_path)
            created.append(engine)
            return engine

        controller = AdaptiveInferenceController(
            quality_controller=self.quality_controller,
            memory_manager=self.memory_manager,
            execution_scheduler=self.execution_scheduler,
            inference_engine_factory=factory,
            evidence_label="MOCK_TEST",
            preflight=AllowedPreflight()
        )

        result = controller.execute_inference(
            task_id="task_integration",
            configurations=[],
            model_path="models/demo.gguf",
            prompt="Hello",
            context_size=256,
            max_tokens=8,
            threads=2,
            temperature=0.0,
            seed=42
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["status"], "INFERENCE_COMPLETED")
        self.assertEqual(result["evidence_label"], "MOCK_TEST")
        self.assertEqual(result["claim_label"], "MOCK_TEST_RESULT")
        self.assertEqual(
            created[0].calls[0]["context_size"],
            256
        )
        self.assertEqual(created[0].calls[0]["seed"], 42)
        self.memory_manager.release.assert_called_once_with(
            "task_integration"
        )

    def test_execute_inference_records_timeout_and_releases_memory(self):
        self.configure_successful_plan()
        created = []

        def factory(model_path):
            engine = MockInferenceEngine(model_path, behavior="timeout")
            created.append(engine)
            return engine

        controller = AdaptiveInferenceController(
            quality_controller=self.quality_controller,
            memory_manager=self.memory_manager,
            execution_scheduler=self.execution_scheduler,
            inference_engine_factory=factory,
            evidence_label="MOCK_TEST",
            preflight=AllowedPreflight()
        )

        result = controller.execute_inference(
            task_id="task_integration",
            configurations=[],
            model_path="models/demo.gguf",
            prompt="Hello"
        )

        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "TIMEOUT")
        self.assertEqual(result["error_type"], "TimeoutError")
        self.assertEqual(len(created), 1)
        self.memory_manager.release.assert_called_once_with(
            "task_integration"
        )

    def test_execute_inference_records_engine_failure(self):
        self.configure_successful_plan()

        def factory(model_path):
            return MockInferenceEngine(model_path, behavior="failure")

        controller = AdaptiveInferenceController(
            quality_controller=self.quality_controller,
            memory_manager=self.memory_manager,
            execution_scheduler=self.execution_scheduler,
            inference_engine_factory=factory,
            evidence_label="MOCK_TEST",
            preflight=AllowedPreflight()
        )

        result = controller.execute_inference(
            task_id="task_integration",
            configurations=[],
            model_path="models/demo.gguf",
            prompt="Hello"
        )

        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "INFERENCE_FAILED")
        self.assertEqual(result["error_type"], "RuntimeError")
        self.memory_manager.release.assert_called_once_with(
            "task_integration"
        )

    def test_execute_inference_rejects_memory_before_engine_creation(self):
        self.quality_controller.select.return_value = {
            "selected_configuration": self.selected_config,
            "status": "QUALITY BUDGET SATISFIED"
        }
        self.memory_manager.allocate.return_value = {
            "success": False,
            "reason": "Insufficient memory for this allocation."
        }

        created = []

        def factory(model_path):
            created.append(model_path)
            return MockInferenceEngine(model_path)

        controller = AdaptiveInferenceController(
            quality_controller=self.quality_controller,
            memory_manager=self.memory_manager,
            execution_scheduler=self.execution_scheduler,
            inference_engine_factory=factory,
            evidence_label="MOCK_TEST",
            preflight=AllowedPreflight()
        )

        result = controller.execute_inference(
            task_id="task_rejected",
            configurations=[],
            model_path="models/demo.gguf",
            prompt="Hello"
        )

        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "INFERENCE_NOT_STARTED")
        self.assertEqual(created, [])
        self.memory_manager.release.assert_not_called()


if __name__ == "__main__":
    unittest.main()
