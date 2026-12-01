import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from engine.cloud.cloud_experiment_adapter import CloudExperimentAdapter
from engine.evaluation.execution_labels import (
    BLOCKED,
    CLOUD_EXECUTION,
    ESTIMATED_RESULT,
    MEASURED,
    MOCKED,
    PREPARED_NOT_EXECUTED,
)
from engine.experiments.result_integrity import (
    REPORT_STATUS_FAILED,
    REPORT_STATUS_INCOMPLETE,
    REPORT_STATUS_VALIDATED,
)


GENERATION_SETTINGS = {
    "context_size": 512,
    "max_tokens": 64,
    "temperature": 0.0,
    "seed": 42,
}
RUNTIME_SETTINGS = {
    "backend": "CPU",
    "threads": 2,
    "n_gpu_layers": 0,
}
MODEL_HASH = "b" * 64


def make_executed_manifest(adapter):
    manifest = adapter.create_manifest(
        model_filename="model.gguf",
        prompts=["Hello"],
        generation_settings=GENERATION_SETTINGS,
        runtime_settings=RUNTIME_SETTINGS,
        model_hash=MODEL_HASH,
        model_size_bytes=4096,
        llama_cpp_version="llama.cpp test-version",
    )
    manifest["status"] = "EXECUTED_CLOUD_CPU"
    manifest["provenance"]["environment"]["executed"] = True
    return manifest


def make_measured_result(manifest, **overrides):
    result = {
        "success": True,
        "return_code": 0,
        "measurement_status": MEASURED,
        "backend": "CPU",
        "output": "Hi",
        "prompt": "Hello",
        "elapsed_seconds": 1.5,
        "model_load_ms": 12.5,
        "prompt_tokens": 10,
        "prompt_tokens_per_second": 100.0,
        "generated_tokens": 4,
        "generation_tokens": 4,
        "generation_tokens_per_second": 40.0,
        "tokens_per_second": 40.0,
        "tokens_per_second_measurement": "REPORTED_BY_LLAMA_CPP",
        "peak_sampled_process_ram_mb": 300.0,
        "model_path": "/kaggle/working/models/model.gguf",
        "model_filename": "model.gguf",
        "model_sha256": MODEL_HASH,
        "model_size_bytes": 4096,
        "llama_cpp_version": "llama.cpp test-version",
        "generation_settings": GENERATION_SETTINGS,
        "runtime_settings": RUNTIME_SETTINGS,
        "manifest_id": manifest["manifest_id"],
        "original_manifest": deepcopy(manifest),
    }
    result.update(overrides)
    return result


class TestCloudExperimentAdapter(unittest.TestCase):

    def test_invalid_provider_rejected(self):
        with self.assertRaises(ValueError):
            CloudExperimentAdapter(provider="local_laptop")

    def test_colab_manifest_is_cloud_and_not_executed(self):
        adapter = CloudExperimentAdapter(provider="colab")

        manifest = adapter.create_manifest(
            model_filename="demo.gguf",
            prompts=["Hello"],
            generation_settings={
                "context_size": 512,
                "max_tokens": 64,
                "temperature": 0.0,
                "seed": 42
            }
        )

        self.assertEqual(manifest["provider"], "colab")
        self.assertEqual(manifest["execution_class"], CLOUD_EXECUTION)
        self.assertEqual(manifest["claim_label"], ESTIMATED_RESULT)
        self.assertEqual(manifest["status"], "PREPARED_NOT_EXECUTED")
        self.assertTrue(manifest["not_local_laptop_performance"])
        self.assertIn("CLOUD_EXECUTION", manifest["setup_cell"])

    def test_kaggle_setup_cell_is_prepared_only(self):
        adapter = CloudExperimentAdapter(provider="kaggle")
        setup_cell = adapter.create_notebook_setup_cell()

        self.assertIn("SELECT_ACCELERATOR_MANUALLY", setup_cell)
        self.assertIn("CLOUD_EXECUTION", setup_cell)

    def test_normalized_cloud_result_cannot_be_local_performance(self):
        adapter = CloudExperimentAdapter(provider="colab")

        result = adapter.normalize_result(
            {
                "success": True,
                "prompt": "Hello",
                "model_path": "cloud/models/demo.gguf",
                "output": "Hi",
                "elapsed_seconds": 1.5,
                "generated_tokens": 4,
                "tokens_per_second": 40.0,
                "peak_sampled_process_ram_mb": 300.0,
                "cpu_usage_percent_average": 20.0,
                "available_ram_gb_minimum": 10.0,
                "used_ram_gb_maximum": 3.0
            }
        )

        self.assertEqual(result["execution_class"], CLOUD_EXECUTION)
        self.assertEqual(result["evidence_label"], CLOUD_EXECUTION)
        self.assertTrue(result["not_local_laptop_performance"])
        self.assertIn("Never present as local", result["claim_limit"])

    def test_normalize_result_requires_metrics(self):
        adapter = CloudExperimentAdapter(provider="kaggle")

        with self.assertRaises(ValueError):
            adapter.normalize_result({"output": "Hi"})

    def test_valid_kaggle_cpu_result_has_manifest_link_and_validated_status(self):
        adapter = CloudExperimentAdapter(
            provider="kaggle",
            dataset_id="kaggle_cpu_validation",
            dataset_version="1.0",
        )
        manifest = make_executed_manifest(adapter)
        result = make_measured_result(manifest)

        normalized = adapter.normalize_result(result, manifest=manifest)

        self.assertEqual(normalized["status"], REPORT_STATUS_VALIDATED)
        self.assertTrue(normalized["integrity"]["is_completed_measured"])
        self.assertEqual(
            normalized["manifest_link"]["manifest_id"],
            manifest["manifest_id"],
        )
        self.assertEqual(
            normalized["manifest_link"]["result_manifest_id"],
            manifest["manifest_id"],
        )
        self.assertEqual(
            normalized["model"]["sha256"],
            MODEL_HASH,
        )
        self.assertEqual(
            normalized["model"]["llama_cpp_version"],
            "llama.cpp test-version",
        )
        self.assertEqual(
            normalized["reproducibility"]["prompt"],
            "Hello",
        )

    def test_measured_result_marks_environment_executed_from_evidence(self):
        adapter = CloudExperimentAdapter(
            provider="kaggle",
            dataset_id="kaggle_cpu_validation",
            dataset_version="1.0",
        )
        manifest = adapter.create_manifest(
            model_filename="model.gguf",
            prompts=["Hello"],
            generation_settings=GENERATION_SETTINGS,
            runtime_settings=RUNTIME_SETTINGS,
            model_hash=MODEL_HASH,
            model_size_bytes=4096,
            llama_cpp_version="llama.cpp test-version",
        )
        self.assertFalse(manifest["provenance"]["environment"]["executed"])

        normalized = adapter.normalize_result(
            make_measured_result(manifest),
            manifest=manifest,
        )

        self.assertEqual(normalized["status"], REPORT_STATUS_VALIDATED)
        self.assertTrue(
            normalized["provenance"]["environment"]["executed"]
        )

    def test_estimated_result_does_not_mark_environment_executed(self):
        adapter = CloudExperimentAdapter(
            provider="kaggle",
            dataset_id="kaggle_cpu_validation",
            dataset_version="1.0",
        )
        manifest = adapter.create_manifest(
            model_filename="model.gguf",
            prompts=["Hello"],
            generation_settings=GENERATION_SETTINGS,
            runtime_settings=RUNTIME_SETTINGS,
            model_hash=MODEL_HASH,
            model_size_bytes=4096,
            llama_cpp_version="llama.cpp test-version",
        )
        result = make_measured_result(manifest, measurement_status="ESTIMATED")

        normalized = adapter.normalize_result(result, manifest=manifest)

        self.assertFalse(
            normalized["provenance"]["environment"]["executed"]
        )
        self.assertFalse(
            normalized["provenance"]["result_provenance"]["is_measured"]
        )
        self.assertTrue(
            normalized["provenance"]["result_provenance"][
                "is_mock_or_estimated"
            ]
        )

    def test_mocked_result_does_not_mark_environment_executed(self):
        adapter = CloudExperimentAdapter(
            provider="kaggle",
            dataset_id="kaggle_cpu_validation",
            dataset_version="1.0",
        )
        manifest = adapter.create_manifest(
            model_filename="model.gguf",
            prompts=["Hello"],
            generation_settings=GENERATION_SETTINGS,
            runtime_settings=RUNTIME_SETTINGS,
            model_hash=MODEL_HASH,
            model_size_bytes=4096,
            llama_cpp_version="llama.cpp test-version",
        )
        result = make_measured_result(manifest, measurement_status=MOCKED)

        normalized = adapter.normalize_result(result, manifest=manifest)

        self.assertFalse(
            normalized["provenance"]["environment"]["executed"]
        )
        self.assertFalse(
            normalized["provenance"]["result_provenance"]["is_measured"]
        )
        self.assertTrue(
            normalized["provenance"]["result_provenance"][
                "is_mock_or_estimated"
            ]
        )

    def test_blocked_result_does_not_mark_environment_executed(self):
        adapter = CloudExperimentAdapter(
            provider="kaggle",
            dataset_id="kaggle_cpu_validation",
            dataset_version="1.0",
        )
        manifest = adapter.create_manifest(
            model_filename="model.gguf",
            prompts=["Hello"],
            generation_settings=GENERATION_SETTINGS,
            runtime_settings=RUNTIME_SETTINGS,
            model_hash=MODEL_HASH,
            model_size_bytes=4096,
            llama_cpp_version="llama.cpp test-version",
        )
        result = make_measured_result(manifest, measurement_status=BLOCKED)

        normalized = adapter.normalize_result(result, manifest=manifest)

        self.assertFalse(
            normalized["provenance"]["environment"]["executed"]
        )
        self.assertFalse(
            normalized["provenance"]["result_provenance"]["is_measured"]
        )

    def test_prepared_manifest_is_not_executed_or_measured(self):
        adapter = CloudExperimentAdapter(
            provider="kaggle",
            dataset_id="kaggle_cpu_validation",
            dataset_version="1.0",
        )
        manifest = adapter.create_manifest(
            model_filename="model.gguf",
            prompts=["Hello"],
            generation_settings=GENERATION_SETTINGS,
            runtime_settings=RUNTIME_SETTINGS,
            model_hash=MODEL_HASH,
            model_size_bytes=4096,
            llama_cpp_version="llama.cpp test-version",
        )
        provenance = manifest["provenance"]

        self.assertFalse(provenance["environment"]["executed"])
        self.assertEqual(
            provenance["measurement_status"],
            PREPARED_NOT_EXECUTED,
        )
        self.assertFalse(provenance["result_provenance"]["is_measured"])
        self.assertTrue(
            provenance["result_provenance"]["is_prepared_only"]
        )
        self.assertTrue(
            provenance["result_provenance"]["is_mock_or_estimated"]
        )

    def test_nested_runtime_cpu_average_reaches_normalized_result(self):
        adapter = CloudExperimentAdapter(
            provider="kaggle",
            dataset_id="kaggle_cpu_validation",
            dataset_version="1.0",
        )
        manifest = adapter.create_manifest(
            model_filename="model.gguf",
            prompts=["Hello"],
            generation_settings=GENERATION_SETTINGS,
            runtime_settings=RUNTIME_SETTINGS,
            model_hash=MODEL_HASH,
            model_size_bytes=4096,
            llama_cpp_version="llama.cpp test-version",
        )
        result = make_measured_result(
            manifest,
            runtime={
                "measurement_type": "real_system_runtime_sampling",
                "sample_count": 12,
                "cpu_usage_percent_average": 37.5,
                "cpu_usage_percent_peak": 51.0,
                "available_ram_gb_minimum": 7.25,
                "used_ram_gb_maximum": 2.75,
            },
        )

        normalized = adapter.normalize_result(result, manifest=manifest)

        runtime = normalized["inference"]["runtime"]
        self.assertEqual(runtime["cpu_usage_percent_average"], 37.5)
        self.assertEqual(runtime["available_ram_gb_minimum"], 7.25)
        self.assertEqual(runtime["used_ram_gb_maximum"], 2.75)

    def test_missing_runtime_cpu_average_stays_null(self):
        adapter = CloudExperimentAdapter(
            provider="kaggle",
            dataset_id="kaggle_cpu_validation",
            dataset_version="1.0",
        )
        manifest = adapter.create_manifest(
            model_filename="model.gguf",
            prompts=["Hello"],
            generation_settings=GENERATION_SETTINGS,
            runtime_settings=RUNTIME_SETTINGS,
            model_hash=MODEL_HASH,
            model_size_bytes=4096,
            llama_cpp_version="llama.cpp test-version",
        )
        result = make_measured_result(
            manifest,
            runtime={
                "measurement_type": "null_runtime_monitor",
                "sample_count": 0,
                "cpu_usage_percent_average": None,
                "available_ram_gb_minimum": None,
                "used_ram_gb_maximum": None,
            },
        )

        normalized = adapter.normalize_result(result, manifest=manifest)

        runtime = normalized["inference"]["runtime"]
        self.assertIsNone(runtime["cpu_usage_percent_average"])
        self.assertIsNone(runtime["available_ram_gb_minimum"])
        self.assertIsNone(runtime["used_ram_gb_maximum"])

    def test_failed_result_does_not_mark_environment_executed(self):
        adapter = CloudExperimentAdapter(
            provider="kaggle",
            dataset_id="kaggle_cpu_validation",
            dataset_version="1.0",
        )
        manifest = adapter.create_manifest(
            model_filename="model.gguf",
            prompts=["Hello"],
            generation_settings=GENERATION_SETTINGS,
            runtime_settings=RUNTIME_SETTINGS,
            model_hash=MODEL_HASH,
            model_size_bytes=4096,
            llama_cpp_version="llama.cpp test-version",
        )

        normalized = adapter.normalize_result(
            {
                "success": False,
                "measurement_status": "FAILED",
                "error_type": "RuntimeError",
                "prompt": "Hello",
                "manifest_id": manifest["manifest_id"],
                "original_manifest": deepcopy(manifest),
            },
            manifest=manifest,
        )

        self.assertFalse(
            normalized["provenance"]["environment"]["executed"]
        )
        self.assertFalse(
            normalized["provenance"]["result_provenance"]["is_measured"]
        )

    def test_failed_result_is_not_completed_or_measured(self):
        adapter = CloudExperimentAdapter(
            provider="kaggle",
            dataset_id="kaggle_cpu_validation",
            dataset_version="1.0",
        )
        manifest = make_executed_manifest(adapter)

        normalized = adapter.normalize_result(
            {
                "success": False,
                "measurement_status": "FAILED",
                "error_type": "RuntimeError",
                "prompt": "Hello",
                "manifest_id": manifest["manifest_id"],
                "original_manifest": deepcopy(manifest),
            },
            manifest=manifest,
        )

        self.assertEqual(normalized["status"], REPORT_STATUS_FAILED)
        self.assertEqual(normalized["measurement_status"], "FAILED")
        self.assertEqual(normalized["claim_label"], "FAILED_RESULT")
        self.assertFalse(normalized["success"])
        self.assertFalse(normalized["integrity"]["is_completed_measured"])
        self.assertIsNone(normalized["inference"]["output"])
        self.assertIsNone(normalized["inference"]["tokens_per_second"])

    def test_missing_timing_metrics_are_incomplete_with_nulls(self):
        adapter = CloudExperimentAdapter(
            provider="kaggle",
            dataset_id="kaggle_cpu_validation",
            dataset_version="1.0",
        )
        manifest = make_executed_manifest(adapter)
        result = make_measured_result(
            manifest,
            prompt_tokens_per_second=None,
            generation_tokens_per_second=None,
            tokens_per_second=None,
        )

        normalized = adapter.normalize_result(result, manifest=manifest)

        self.assertEqual(normalized["status"], REPORT_STATUS_INCOMPLETE)
        self.assertEqual(normalized["claim_label"], "INCOMPLETE_RESULTS")
        self.assertFalse(normalized["integrity"]["is_completed_measured"])
        self.assertIsNone(
            normalized["inference"]["prompt_tokens_per_second"]
        )
        self.assertIsNone(
            normalized["inference"]["generation_tokens_per_second"]
        )
        self.assertIsNone(normalized["inference"]["tokens_per_second"])
        self.assertEqual(normalized["inference"]["elapsed_seconds"], 1.5)

    def test_save_manifest_writes_json(self):
        with tempfile.TemporaryDirectory() as directory:
            adapter = CloudExperimentAdapter(
                provider="colab",
                output_dir=Path(directory)
            )
            manifest = adapter.create_manifest(
                model_filename="demo.gguf",
                prompts=["Hello"],
                generation_settings={"max_tokens": 8}
            )

            path = adapter.save_manifest(manifest)
            saved = json.loads(
                Path(path).read_text(encoding="utf-8")
            )

            self.assertEqual(
                saved["execution_class"],
                CLOUD_EXECUTION
            )
            self.assertTrue(path.is_file())


if __name__ == "__main__":
    unittest.main()
