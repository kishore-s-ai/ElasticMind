import hashlib
import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from engine.evaluation.execution_labels import BLOCKED, CLOUD_EXECUTION, MEASURED
from engine.experiments.result_integrity import (
    REPORT_STATUS_FAILED,
    REPORT_STATUS_INCOMPLETE,
    REPORT_STATUS_VALIDATED,
)
from experiments.cloud.kaggle_cpu_validation import (
    DEFAULT_SOURCE_FILES,
    KaggleCpuValidationRunner,
)


VERSION = "llama.cpp test-version"
PROMPT = "What is the capital of France?"


class AllowedPreflight:
    def __init__(self):
        self.calls = []

    def check(self, model_path=None, expected_download_gb=0.0):
        self.calls.append((model_path, expected_download_gb))
        return {
            "status": "READY",
            "allowed": True,
            "action": "ALLOW_INFERENCE",
            "reasons": [],
            "model_file": {
                "path": model_path,
                "exists": True,
                "suffix": ".gguf",
                "size_gb": 0.001
            },
            "memory": {
                "available_ram_gb": 8.0,
                "measurement_type": "stub_snapshot"
            },
            "disk": {
                "free_gb": 10.0,
                "measurement_type": "stub_snapshot"
            },
            "expected_download_gb": expected_download_gb,
            "estimate_only": False
        }


class BlockedPreflight(AllowedPreflight):
    def check(self, model_path=None, expected_download_gb=0.0):
        report = super().check(model_path, expected_download_gb)
        report.update({
            "status": "BLOCKED",
            "allowed": False,
            "action": "BLOCK_INFERENCE",
            "reasons": ["Available RAM is below the 2.0 GB target."]
        })
        return report


class FakeEngine:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def run(self, **kwargs):
        self.calls.append(kwargs)
        return deepcopy(self.result)


class RecordingFactory:
    def __init__(self, result):
        self.result = result
        self.calls = []
        self.engines = []

    def __call__(
        self,
        model_path,
        llama_cli_path,
        llama_cpp_version,
        runtime_monitor_factory=None
    ):
        self.calls.append({
            "model_path": model_path,
            "llama_cli_path": llama_cli_path,
            "llama_cpp_version": llama_cpp_version,
            "runtime_monitor_factory": runtime_monitor_factory
        })
        engine = FakeEngine(self.result)
        self.engines.append(engine)
        return engine


def make_result(**overrides):
    result = {
        "success": True,
        "return_code": 0,
        "measurement_status": MEASURED,
        "backend": "CPU",
        "output": "Paris",
        "elapsed_seconds": 1.25,
        "model_load_ms": 10.0,
        "prompt_eval_ms": 20.0,
        "generation_ms": 30.0,
        "prompt_tokens": 10,
        "prompt_tokens_per_second": 100.0,
        "generation_tokens": 4,
        "generated_tokens": 4,
        "generation_tokens_per_second": 40.0,
        "tokens_per_second": 40.0,
        "tokens_per_second_measurement": "REPORTED_BY_LLAMA_CPP",
        "peak_sampled_process_ram_mb": 300.0,
        "runtime": {
            "measurement_type": "stub_runtime_monitor",
            "cpu_usage_percent_average": 5.0,
            "available_ram_gb_minimum": 7.0,
            "used_ram_gb_maximum": 2.0
        }
    }
    result.update(overrides)
    return result


class TestKaggleCpuValidationRunner(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        for relative_path in DEFAULT_SOURCE_FILES:
            path = self.root / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("source", encoding="utf-8")

        self.executable = self.root / "llama-cli"
        self.executable.write_text("executable", encoding="utf-8")
        os.chmod(str(self.executable), 0o700)

        self.model_path = self.root / "models" / "model.gguf"
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_path.write_bytes(b"gguf-model-bytes")

        self.output_dir = self.root / "reports"

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_runner(self, result=None, preflight=None, **overrides):
        factory = RecordingFactory(result or make_result())
        preflight = preflight or AllowedPreflight()
        kwargs = {
            "project_root": self.root,
            "model_path": self.model_path,
            "llama_cli_path": self.executable,
            "prompt": PROMPT,
            "output_dir": self.output_dir,
            "preflight": preflight,
            "version_reader": lambda path: VERSION,
            "engine_factory": factory,
        }
        kwargs.update(overrides)
        runner = KaggleCpuValidationRunner(**kwargs)
        return runner, factory, preflight

    def test_prepare_verifies_sources_and_saves_prepared_manifest(self):
        runner, factory, preflight = self.create_runner()

        context = runner.prepare()

        self.assertEqual(
            context["source_verification"]["status"],
            "VERIFIED"
        )
        self.assertEqual(
            context["executable"]["path"],
            str(self.executable)
        )
        self.assertEqual(
            context["model"]["path"],
            str(self.model_path)
        )
        expected_hash = hashlib.sha256(
            self.model_path.read_bytes()
        ).hexdigest()
        self.assertEqual(context["model"]["sha256"], expected_hash)
        self.assertEqual(
            context["model"]["size_bytes"],
            self.model_path.stat().st_size
        )
        self.assertEqual(context["llama_cpp_version"], VERSION)
        self.assertEqual(
            preflight.calls,
            [(str(self.model_path), 0.0)]
        )
        self.assertEqual(
            context["manifest"]["status"],
            "PREPARED_NOT_EXECUTED"
        )
        self.assertTrue(Path(context["manifest_path"]).is_file())
        self.assertEqual(factory.calls, [])

    def test_discovery_finds_single_existing_gguf_and_executable(self):
        input_dir = self.root / "kaggle_input"
        input_dir.mkdir(parents=True, exist_ok=True)
        discovered_model = input_dir / "discovered.gguf"
        discovered_model.write_bytes(b"discovered-model")
        runner, factory, preflight = self.create_runner(
            model_path=None,
            llama_cli_path=None,
            model_search_roots=[input_dir],
            llama_cli_candidates=[self.executable]
        )

        context = runner.prepare()

        self.assertEqual(
            context["model"]["path"],
            str(discovered_model)
        )
        self.assertEqual(preflight.calls[0][0], str(discovered_model))
        self.assertEqual(factory.calls, [])

    def test_successful_run_creates_validated_cloud_report(self):
        runner, factory, preflight = self.create_runner()

        report = runner.run()

        self.assertEqual(report["status"], REPORT_STATUS_VALIDATED)
        self.assertTrue(report["success"])
        self.assertEqual(report["execution_class"], CLOUD_EXECUTION)
        self.assertEqual(report["evidence_label"], CLOUD_EXECUTION)
        self.assertNotEqual(report["claim_label"], "MEASURED_LOCAL_RESULT")
        self.assertTrue(report["not_local_laptop_performance"])
        self.assertEqual(report["runner_checks"], {
            "execution_class_is_cloud": True,
            "not_local_laptop_performance": True,
            "execution_labels_valid": True,
            "manifest_id_matches": True,
            "result_manifest_id_matches": True,
            "manifest_hash_matches": True,
            "embedded_manifest_hash_matches": True,
            "embedded_manifest_in_result": True,
            "runtime_backend_cpu": True,
            "gpu_offload_disabled": True,
        })
        self.assertEqual(
            report["integrity"]["status"],
            REPORT_STATUS_VALIDATED
        )
        self.assertEqual(
            report["measurements"]["wall_clock_elapsed_seconds"],
            1.25
        )
        self.assertEqual(
            report["measurements"]["prompt_tokens_per_second"],
            100.0
        )
        self.assertEqual(
            report["measurements"]["generation_tokens_per_second"],
            40.0
        )
        self.assertEqual(
            report["measurements"]["peak_sampled_process_ram_mb"],
            300.0
        )
        self.assertEqual(
            factory.engines[0].calls[0]["n_gpu_layers"],
            0
        )
        self.assertEqual(
            factory.calls[0]["llama_cpp_version"],
            VERSION
        )
        self.assertEqual(
            preflight.calls[0][1],
            0.0
        )

        saved = json.loads(
            Path(report["saved_path"]).read_text(encoding="utf-8")
        )
        self.assertEqual(saved["status"], REPORT_STATUS_VALIDATED)
        self.assertTrue(Path(saved["manifest_path"]).is_file())

    def test_successful_run_marks_environment_executed_from_evidence(self):
        runner, factory, preflight = self.create_runner()

        report = runner.run()

        self.assertEqual(report["status"], REPORT_STATUS_VALIDATED)
        self.assertTrue(
            report["normalized_result"]["provenance"]["environment"][
                "executed"
            ]
        )

    def test_measured_runtime_cpu_reaches_final_report(self):
        runner, factory, preflight = self.create_runner()

        report = runner.run()

        runtime = report["normalized_result"]["inference"]["runtime"]
        self.assertEqual(runtime["cpu_usage_percent_average"], 5.0)
        self.assertEqual(runtime["available_ram_gb_minimum"], 7.0)
        self.assertEqual(runtime["used_ram_gb_maximum"], 2.0)

    def test_preflight_block_does_not_start_engine(self):
        runner, factory, preflight = self.create_runner(
            preflight=BlockedPreflight()
        )

        report = runner.run()

        self.assertEqual(report["status"], REPORT_STATUS_FAILED)
        self.assertEqual(report["measurement_status"], BLOCKED)
        self.assertEqual(report["claim_label"], "BLOCKED_RESULT")
        self.assertFalse(report["success"])
        self.assertEqual(report["failure"]["stage"], "preflight")
        self.assertFalse(report["integrity"]["is_completed_measured"])
        self.assertEqual(factory.calls, [])
        self.assertEqual(preflight.calls[0][1], 0.0)

        saved = json.loads(
            Path(report["saved_path"]).read_text(encoding="utf-8")
        )
        self.assertEqual(saved["status"], REPORT_STATUS_FAILED)

    def test_incomplete_metrics_are_not_validated(self):
        result = make_result(
            prompt_tokens_per_second=None,
            generation_tokens_per_second=None
        )
        runner, factory, preflight = self.create_runner(result=result)

        report = runner.run()

        self.assertEqual(report["status"], REPORT_STATUS_INCOMPLETE)
        self.assertFalse(report["success"])
        self.assertIsNone(
            report["measurements"]["prompt_tokens_per_second"]
        )
        self.assertIsNone(
            report["measurements"]["generation_tokens_per_second"]
        )
        self.assertEqual(
            report["measurements"]["wall_clock_elapsed_seconds"],
            1.25
        )
        self.assertEqual(
            report["normalized_result"]["inference"]["generated_tokens"],
            4
        )
        self.assertEqual(len(factory.engines[0].calls), 1)

    def test_gpu_offload_is_rejected_before_engine_or_manifest(self):
        runner, factory, preflight = self.create_runner(
            runtime_settings={
                "backend": "CPU",
                "threads": 2,
                "n_gpu_layers": 1
            }
        )

        report = runner.run()

        self.assertEqual(report["status"], REPORT_STATUS_FAILED)
        self.assertEqual(
            report["failure"]["stage"],
            "configuration_validation"
        )
        self.assertIsNone(report["manifest_id"])
        self.assertIsNone(report["manifest_path"])
        self.assertEqual(factory.calls, [])
        self.assertEqual(len(preflight.calls), 1)

    def test_conflicting_local_execution_class_is_not_validated(self):
        result = make_result(execution_class="LOCAL_CPU_EXECUTION")
        runner, factory, preflight = self.create_runner(result=result)

        report = runner.run()

        self.assertEqual(report["status"], REPORT_STATUS_FAILED)
        self.assertEqual(report["execution_class"], CLOUD_EXECUTION)
        self.assertEqual(report["evidence_label"], CLOUD_EXECUTION)
        self.assertFalse(report["integrity"]["is_completed_measured"])
        self.assertFalse(report["success"])
        self.assertEqual(len(factory.engines[0].calls), 1)

    def test_default_source_files_include_model_sources(self):
        self.assertIn(
            Path("engine/models/model_catalog.py"),
            DEFAULT_SOURCE_FILES,
        )
        self.assertIn(
            Path("engine/models/model_analyzer.py"),
            DEFAULT_SOURCE_FILES,
        )

    def test_missing_model_catalog_is_detected_before_inference(self):
        (self.root / "engine" / "models" / "model_catalog.py").unlink()
        runner, factory, preflight = self.create_runner()

        report = runner.run()

        self.assertEqual(report["status"], REPORT_STATUS_FAILED)
        self.assertEqual(report["failure"]["stage"], "source_verification")
        self.assertFalse(report["success"])
        self.assertEqual(factory.calls, [])
        self.assertEqual(len(preflight.calls), 0)

    def test_missing_model_analyzer_is_detected_before_inference(self):
        (self.root / "engine" / "models" / "model_analyzer.py").unlink()
        runner, factory, preflight = self.create_runner()

        report = runner.run()

        self.assertEqual(report["status"], REPORT_STATUS_FAILED)
        self.assertEqual(report["failure"]["stage"], "source_verification")
        self.assertFalse(report["success"])
        self.assertEqual(factory.calls, [])
        self.assertEqual(len(preflight.calls), 0)


if __name__ == "__main__":
    unittest.main()
