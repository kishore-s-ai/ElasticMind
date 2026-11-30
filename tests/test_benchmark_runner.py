import json
import tempfile
import unittest
from pathlib import Path

from engine.inference.benchmark_runner import BenchmarkRunner
from engine.inference.experiment_configs import experiment_pair


class AllowedPreflight:
    def check(self, model_path=None, expected_download_gb=0.0):
        return {
            "allowed": True,
            "status": "READY",
            "action": "ALLOW_INFERENCE",
            "reasons": [],
            "model_file": None,
            "expected_download_gb": expected_download_gb
        }

    def get_memory_snapshot(self):
        return {
            "available_ram_gb": 3.0,
            "measurement_type": "stub_snapshot"
        }


class BlockedPreflight(AllowedPreflight):
    def check(self, model_path=None, expected_download_gb=0.0):
        return {
            "allowed": False,
            "status": "BLOCKED",
            "action": "BLOCK_INFERENCE",
            "reasons": ["RAM too low"],
            "model_file": None,
            "expected_download_gb": expected_download_gb
        }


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
            "elapsed_seconds": 1.25,
            "model_load_ms": 100.0,
            "prompt_eval_ms": 10.0,
            "generation_ms": 50.0,
            "generated_tokens": 2,
            "tokens_per_second": 40.0,
            "peak_sampled_process_ram_mb": 300.0,
            "runtime": {
                "measurement_type": "stub_runtime_monitor",
                "cpu_usage_percent_average": 12.0,
                "available_ram_gb_minimum": 1.5,
                "used_ram_gb_maximum": 5.5
            }
        }


class FailingEngineFactory:
    def __init__(self, model_path):
        raise RuntimeError("llama-cli failed")


class TestBenchmarkRunner(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_runner(self, preflight=None, factory=None):
        return BenchmarkRunner(
            preflight=preflight or AllowedPreflight(),
            inference_engine_factory=factory or FakeEngine,
            output_dir=self.output_dir,
            evidence_label="MOCK_TEST"
        )

    def test_successful_run_saves_one_json_record(self):
        runner = self.create_runner()

        result = runner.run(
            model_path="models/demo.gguf",
            prompt="What is the capital of France?",
            config_name="q4_k_m_baseline",
            context_size=512,
            max_tokens=8,
            threads=4,
            candidate_id="smollm2_360m_q4_k_m"
        )

        files = list(self.output_dir.glob("*.json"))

        self.assertEqual(len(files), 1)
        self.assertTrue(result["success"])
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(result["inference"]["output"], "Paris")
        self.assertEqual(
            result["configuration"]["candidate_id"],
            "smollm2_360m_q4_k_m"
        )

        saved = json.loads(
            Path(result["saved_path"]).read_text(encoding="utf-8")
        )

        self.assertEqual(saved["run_id"], result["run_id"])
        self.assertEqual(saved["status"], "COMPLETED")
        self.assertEqual(
            saved["system_memory_before"]["available_ram_gb"],
            3.0
        )

    def test_blocked_run_does_not_start_engine(self):
        created = []

        def factory(model_path):
            created.append(model_path)
            return FakeEngine(model_path)

        runner = self.create_runner(
            preflight=BlockedPreflight(),
            factory=factory
        )

        result = runner.run(
            model_path="models/demo.gguf",
            prompt="Hello",
            config_name="blocked"
        )

        files = list(self.output_dir.glob("*.json"))

        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "BLOCKED_BY_PREFLIGHT")
        self.assertEqual(created, [])
        self.assertEqual(len(files), 1)

    def test_engine_failure_is_recorded(self):
        runner = self.create_runner(factory=FailingEngineFactory)

        result = runner.run(
            model_path="models/demo.gguf",
            prompt="Hello",
            config_name="failed"
        )

        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["error_type"], "RuntimeError")
        self.assertEqual(
            len(list(self.output_dir.glob("*.json"))),
            1
        )

    def test_empty_prompt_rejected(self):
        runner = self.create_runner()

        with self.assertRaises(ValueError):
            runner.run(
                model_path="models/demo.gguf",
                prompt="",
                config_name="invalid"
            )

    def test_invalid_threads_rejected(self):
        runner = self.create_runner()

        with self.assertRaises(ValueError):
            runner.run(
                model_path="models/demo.gguf",
                prompt="Hello",
                config_name="invalid",
                threads=0
            )

    def test_generation_settings_are_passed_to_engine(self):
        instances = []

        class RecordingEngine(FakeEngine):
            def __init__(self, model_path):
                super().__init__(model_path)
                self.received_calls = []
                instances.append(self)

            def run(self, **kwargs):
                self.received_calls.append(kwargs)
                return super().run(**kwargs)

        runner = self.create_runner(factory=RecordingEngine)

        runner.run(
            model_path="models/demo.gguf",
            prompt="Hello",
            config_name="settings_test",
            generation_settings={
                "context_size": 256,
                "max_tokens": 8,
                "temperature": 0.0,
                "seed": 42
            }
        )

        call = instances[0].received_calls[0]

        self.assertEqual(call["context_size"], 256)
        self.assertEqual(call["max_tokens"], 8)
        self.assertEqual(call["temperature"], 0.0)
        self.assertEqual(call["seed"], 42)

    def test_run_experiment_pair_saves_comparison_report(self):
        runner = self.create_runner()

        report = runner.run_experiment_pair(
            model_path="models/demo.gguf",
            prompts=["What is the capital of France?"],
            pair=experiment_pair()
        )

        self.assertTrue(report["success"])
        self.assertEqual(
            report["status"],
            "PAIRED_EXPERIMENT_COMPLETED"
        )
        self.assertEqual(len(report["runs"]), 1)
        self.assertEqual(len(report["comparisons"]), 1)
        self.assertEqual(report["evidence_label"], "MOCK_TEST")
        self.assertEqual(
            report["comparisons"][0]["evidence_label"],
            "MOCK_TEST"
        )
        self.assertTrue(Path(report["saved_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
