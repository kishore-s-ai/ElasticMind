import unittest
from copy import deepcopy

from engine.evaluation.execution_labels import (
    CLOUD_EXECUTION,
    ESTIMATED_RESULT,
    LOCAL_CPU_EXECUTION,
    MEASURED,
    PREPARED_NOT_EXECUTED,
)
from engine.experiments.provenance import ExperimentProvenanceBuilder
from engine.experiments.result_integrity import (
    REPORT_STATUS_FAILED,
    REPORT_STATUS_INCOMPLETE,
    REPORT_STATUS_VALIDATED,
    build_integrity_report,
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
MODEL_HASH = "a" * 64


def make_cloud_manifest(model_hash=MODEL_HASH):
    from engine.cloud.cloud_experiment_adapter import CloudExperimentAdapter

    adapter = CloudExperimentAdapter(
        provider="kaggle",
        dataset_id="kaggle_cpu_validation",
        dataset_version="1.0",
    )
    return adapter.create_manifest(
        model_filename="model.gguf",
        prompts=["Hello"],
        generation_settings=GENERATION_SETTINGS,
        runtime_settings=RUNTIME_SETTINGS,
        model_hash=model_hash,
        model_size_bytes=4096,
        llama_cpp_version="llama.cpp test-version",
    )


def make_cloud_result(manifest, **overrides):
    result = {
        "success": True,
        "return_code": 0,
        "measurement_status": MEASURED,
        "backend": "CPU",
        "output": "Hi",
        "prompt": "Hello",
        "elapsed_seconds": 1.5,
        "model_load_ms": 12.5,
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


def make_local_manifest():
    provenance = ExperimentProvenanceBuilder().build(
        execution_class=LOCAL_CPU_EXECUTION,
        measurement_status=PREPARED_NOT_EXECUTED,
        result_source="unit_test",
        model_name="model.gguf",
        model_format="GGUF",
        model_hash=MODEL_HASH,
        configuration={
            "provider": "local",
            "generation_settings": GENERATION_SETTINGS,
            "runtime_settings": RUNTIME_SETTINGS,
        },
        environment={"backend": "CPU", "provider": "local"},
        dataset_id="local_cpu_validation",
        dataset_version="1.0",
    )
    return {
        "schema_version": "1.0",
        "manifest_id": "local_manifest",
        "provenance": provenance,
        "execution_class": LOCAL_CPU_EXECUTION,
        "status": "PREPARED",
        "prompts": ["Hello"],
        "generation_settings": GENERATION_SETTINGS,
        "runtime_settings": RUNTIME_SETTINGS,
    }


class TestResultIntegrity(unittest.TestCase):

    def test_valid_measured_kaggle_cpu_execution(self):
        manifest = make_cloud_manifest()
        result = make_cloud_result(manifest)

        report = build_integrity_report(
            manifest,
            result,
            expected_execution_class=CLOUD_EXECUTION,
            provider="kaggle",
        )

        self.assertEqual(report["status"], REPORT_STATUS_VALIDATED)
        self.assertTrue(report["is_completed_measured"])
        self.assertEqual(report["claim_label"], CLOUD_EXECUTION)
        self.assertTrue(report["execution_context"]["is_kaggle_cpu"])
        self.assertEqual(report["label_validation_errors"], [])
        self.assertEqual(
            report["reproducibility"]["model"]["sha256"],
            MODEL_HASH,
        )

    def test_missing_model_hash_is_not_fabricated(self):
        manifest = make_cloud_manifest(model_hash=None)
        result = make_cloud_result(
            manifest,
            model_sha256=None,
            model_hash=None,
        )

        report = build_integrity_report(
            manifest,
            result,
            expected_execution_class=CLOUD_EXECUTION,
            provider="kaggle",
        )

        self.assertEqual(report["status"], REPORT_STATUS_INCOMPLETE)
        self.assertIsNone(report["reproducibility"]["model"]["sha256"])
        self.assertFalse(report["is_completed_measured"])
        self.assertIn("Model sha256 is missing.", report["reasons"])

    def test_missing_timing_metrics_are_null_and_incomplete(self):
        manifest = make_cloud_manifest()
        result = make_cloud_result(
            manifest,
            prompt_tokens_per_second=None,
            generation_tokens_per_second=None,
            tokens_per_second=None,
        )

        report = build_integrity_report(
            manifest,
            result,
            expected_execution_class=CLOUD_EXECUTION,
            provider="kaggle",
        )

        self.assertEqual(report["status"], REPORT_STATUS_INCOMPLETE)
        self.assertFalse(report["is_completed_measured"])
        self.assertIsNone(
            report["separate_measurements"]["prompt_tokens_per_second"]
        )
        self.assertIsNone(
            report["separate_measurements"]["generation_tokens_per_second"]
        )
        self.assertEqual(
            report["separate_measurements"]["wall_clock_elapsed_seconds"],
            1.5,
        )
        self.assertEqual(
            report["separate_measurements"]["peak_sampled_process_ram_mb"],
            300.0,
        )

    def test_failed_inference_cannot_be_validated(self):
        manifest = make_cloud_manifest()
        result = make_cloud_result(
            manifest,
            success=False,
            error_type="RuntimeError",
            output=None,
        )

        report = build_integrity_report(
            manifest,
            result,
            expected_execution_class=CLOUD_EXECUTION,
            provider="kaggle",
        )

        self.assertEqual(report["status"], REPORT_STATUS_FAILED)
        self.assertEqual(report["execution_status"], REPORT_STATUS_FAILED)
        self.assertFalse(report["is_completed_measured"])
        self.assertIsNone(report["separate_measurements"]["output"]
                          if "output" in report["separate_measurements"]
                          else None)

    def test_incorrect_execution_labels_fail(self):
        manifest = make_cloud_manifest()
        result = make_cloud_result(
            manifest,
            execution_class=LOCAL_CPU_EXECUTION,
            evidence_label=CLOUD_EXECUTION,
        )

        report = build_integrity_report(
            manifest,
            result,
            expected_execution_class=CLOUD_EXECUTION,
            provider="kaggle",
        )

        self.assertEqual(report["status"], REPORT_STATUS_FAILED)
        self.assertFalse(report["checks"]["execution_classes_consistent"])
        self.assertFalse(report["checks"]["execution_labels_valid"])

    def test_manifest_result_linkage(self):
        manifest = make_cloud_manifest()
        result = make_cloud_result(manifest, manifest_id="different_manifest")

        report = build_integrity_report(
            manifest,
            result,
            expected_execution_class=CLOUD_EXECUTION,
            provider="kaggle",
        )

        self.assertEqual(report["status"], REPORT_STATUS_INCOMPLETE)
        self.assertFalse(report["checks"]["manifest_id_linked"])
        self.assertEqual(
            report["reproducibility"]["manifest_link"]["manifest_id"],
            manifest["manifest_id"],
        )
        self.assertIsNotNone(
            report["reproducibility"]["manifest_link"]["manifest_hash"]
        )

    def test_reproducibility_metadata_preserved(self):
        manifest = make_cloud_manifest()
        result = make_cloud_result(manifest)

        report = build_integrity_report(
            manifest,
            result,
            expected_execution_class=CLOUD_EXECUTION,
            provider="kaggle",
        )
        reproducibility = report["reproducibility"]

        self.assertEqual(reproducibility["prompt"], "Hello")
        self.assertEqual(
            reproducibility["generation_settings"]["seed"],
            42,
        )
        self.assertEqual(
            reproducibility["runtime_settings"]["n_gpu_layers"],
            0,
        )
        self.assertEqual(reproducibility["model"]["size_bytes"], 4096)
        self.assertEqual(
            reproducibility["model"]["llama_cpp_version"],
            "llama.cpp test-version",
        )
        self.assertIsNotNone(reproducibility["configuration_hash"])

    def test_manifest_model_metadata_is_used_when_result_omits_it(self):
        manifest = make_cloud_manifest()
        result = make_cloud_result(manifest)
        for field in (
            "model_sha256",
            "model_size_bytes",
            "llama_cpp_version",
        ):
            result.pop(field, None)

        report = build_integrity_report(
            manifest,
            result,
            expected_execution_class=CLOUD_EXECUTION,
            provider="kaggle",
        )

        self.assertEqual(report["status"], REPORT_STATUS_VALIDATED)
        self.assertTrue(report["is_completed_measured"])
        self.assertEqual(
            report["reproducibility"]["model"]["sha256"],
            MODEL_HASH,
        )
        self.assertEqual(
            report["reproducibility"]["model"]["size_bytes"],
            4096,
        )
        self.assertEqual(
            report["reproducibility"]["model"]["llama_cpp_version"],
            "llama.cpp test-version",
        )

    def test_local_cpu_and_cloud_execution_are_separated(self):
        local_manifest = make_local_manifest()
        local_result = make_cloud_result(local_manifest)

        local_report = build_integrity_report(
            local_manifest,
            local_result,
            expected_execution_class=LOCAL_CPU_EXECUTION,
            provider=None,
        )
        cloud_conflict_report = build_integrity_report(
            local_manifest,
            local_result,
            expected_execution_class=CLOUD_EXECUTION,
            provider="kaggle",
        )

        self.assertEqual(local_report["status"], REPORT_STATUS_VALIDATED)
        self.assertEqual(
            local_report["execution_context"]["expected_execution_class"],
            LOCAL_CPU_EXECUTION,
        )
        self.assertEqual(cloud_conflict_report["status"], REPORT_STATUS_FAILED)
        self.assertFalse(
            cloud_conflict_report["checks"]["execution_classes_consistent"]
        )

    def test_unlabelled_result_uses_estimated_result_without_name_error(self):
        report = build_integrity_report(
            manifest=None,
            result={"output": "Hi"},
            expected_execution_class=None,
            provider=None,
        )

        self.assertEqual(report["claim_label"], ESTIMATED_RESULT)
        self.assertEqual(report["label_validation_errors"], [])
        self.assertEqual(report["status"], REPORT_STATUS_INCOMPLETE)


if __name__ == "__main__":
    unittest.main()
