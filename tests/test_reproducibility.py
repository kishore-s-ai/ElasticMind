import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from engine.evaluation.execution_labels import (
    CLOUD_EXECUTION,
    ESTIMATED_RESULT,
    LOCAL_CPU_EXECUTION,
    MOCK_TEST,
    PREPARED_NOT_EXECUTED
)
from engine.experiments.provenance import ExperimentProvenanceBuilder
from engine.experiments.reproducibility import ReproducibilityValidator


def base_configuration(name="baseline", threads=2):
    return {
        "name": name,
        "generation_settings": {
            "context_size": 512,
            "max_tokens": 64,
            "temperature": 0.0,
            "seed": 42
        },
        "runtime_settings": {
            "threads": threads,
            "n_gpu_layers": 0
        }
    }


class TestReproducibilityValidator(unittest.TestCase):

    def setUp(self):
        self.builder = ExperimentProvenanceBuilder()
        self.validator = ReproducibilityValidator()

    def make_manifest(
        self,
        execution_class=LOCAL_CPU_EXECUTION,
        measurement_status="MEASURED",
        model_name="demo.gguf",
        dataset_id="evaluation_set_v1",
        dataset_version="1.0",
        configuration=None,
        environment=None,
        result_source="unit_test",
        include_results=False
    ):
        provenance = self.builder.build(
            execution_class=execution_class,
            measurement_status=measurement_status,
            result_source=result_source,
            model_name=model_name,
            model_format="GGUF",
            configuration=configuration or base_configuration(),
            environment=environment or {"backend": "CPU"},
            dataset_id=dataset_id,
            dataset_version=dataset_version
        )

        manifest = {
            "schema_version": "1.0",
            "status": "COMPLETED",
            "provenance": provenance
        }

        if include_results:
            manifest["inference"] = {
                "elapsed_seconds": 1.0,
                "tokens_per_second": 10.0
            }

        return manifest

    def test_valid_manifest(self):
        validation = self.validator.validate_manifest(
            self.make_manifest()
        )

        self.assertTrue(validation["valid"])
        self.assertTrue(validation["can_compare"])
        self.assertEqual(validation["reasons"], [])

    def test_missing_provenance_rejected(self):
        validation = self.validator.validate_manifest({"status": "OK"})

        self.assertFalse(validation["valid"])
        self.assertIn(
            "Missing provenance.",
            validation["reasons"]
        )

    def test_missing_dataset_rejected(self):
        manifest = self.make_manifest(dataset_id="UNSPECIFIED")

        validation = self.validator.validate_manifest(manifest)

        self.assertFalse(validation["valid"])
        self.assertTrue(any(
            "dataset" in reason.lower()
            for reason in validation["reasons"]
        ))

    def test_missing_model_information_rejected(self):
        manifest = self.make_manifest()
        manifest["provenance"]["model"]["format"] = "UNSPECIFIED"

        validation = self.validator.validate_manifest(manifest)

        self.assertFalse(validation["valid"])
        self.assertTrue(any(
            "model" in reason.lower()
            for reason in validation["reasons"]
        ))

    def test_configuration_hash_mismatch_rejected(self):
        manifest = self.make_manifest()
        manifest["provenance"]["configuration"]["generation_settings"][
            "max_tokens"
        ] = 128

        validation = self.validator.validate_manifest(manifest)

        self.assertFalse(validation["valid"])
        self.assertIn(
            "Configuration hash mismatch.",
            validation["reasons"]
        )

    def test_mock_result_marked_measured_rejected(self):
        manifest = self.make_manifest(
            execution_class=MOCK_TEST,
            measurement_status="MEASURED"
        )

        validation = self.validator.validate_manifest(manifest)

        self.assertFalse(validation["valid"])
        self.assertTrue(any(
            "Mock or estimated" in reason
            for reason in validation["reasons"]
        ))

    def test_estimated_result_marked_measured_rejected(self):
        manifest = self.make_manifest(
            execution_class=ESTIMATED_RESULT,
            measurement_status="MEASURED"
        )

        validation = self.validator.validate_manifest(manifest)

        self.assertFalse(validation["valid"])

    def test_prepared_cloud_without_results_is_valid_but_not_comparable(self):
        manifest = self.make_manifest(
            execution_class=CLOUD_EXECUTION,
            measurement_status=PREPARED_NOT_EXECUTED,
            environment={"provider": "colab", "executed": False}
        )
        manifest["status"] = PREPARED_NOT_EXECUTED

        validation = self.validator.validate_manifest(manifest)

        self.assertTrue(validation["valid"])
        self.assertFalse(validation["can_compare"])

    def test_prepared_cloud_with_results_rejected(self):
        manifest = self.make_manifest(
            execution_class=CLOUD_EXECUTION,
            measurement_status=PREPARED_NOT_EXECUTED,
            environment={"provider": "colab", "executed": False},
            include_results=True
        )
        manifest["status"] = PREPARED_NOT_EXECUTED

        validation = self.validator.validate_manifest(manifest)

        self.assertFalse(validation["valid"])
        self.assertTrue(any(
            "Prepared cloud experiment" in reason
            for reason in validation["reasons"]
        ))

    def test_compatible_pair_is_valid(self):
        baseline = self.make_manifest(
            configuration=base_configuration("baseline", threads=2)
        )
        optimized = self.make_manifest(
            configuration=base_configuration("optimized", threads=4)
        )

        validation = self.validator.validate_pair(baseline, optimized)

        self.assertTrue(validation["valid"])
        self.assertEqual(validation["reasons"], [])
        self.assertEqual(
            validation["checks"]["configuration_mismatches"],
            []
        )

    def test_incompatible_environment_rejected(self):
        baseline = self.make_manifest(
            environment={"backend": "CPU", "provider": "local"}
        )
        optimized = self.make_manifest(
            environment={"backend": "CPU", "provider": "cloud"}
        )

        validation = self.validator.validate_pair(baseline, optimized)

        self.assertFalse(validation["valid"])
        self.assertTrue(any(
            "environments" in reason
            for reason in validation["reasons"]
        ))

    def test_model_identity_mismatch_rejected(self):
        baseline = self.make_manifest(model_name="demo_q4.gguf")
        optimized = self.make_manifest(model_name="demo_q5.gguf")

        validation = self.validator.validate_pair(baseline, optimized)

        self.assertFalse(validation["valid"])
        self.assertIn(
            "Model identity mismatch.",
            validation["reasons"]
        )

    def test_dataset_mismatch_rejected(self):
        baseline = self.make_manifest(dataset_version="1.0")
        optimized = self.make_manifest(dataset_version="1.1")

        validation = self.validator.validate_pair(baseline, optimized)

        self.assertFalse(validation["valid"])
        self.assertIn("Dataset mismatch.", validation["reasons"])

    def test_configuration_mismatch_rejected(self):
        baseline = self.make_manifest(
            configuration=base_configuration("baseline", threads=2)
        )
        optimized = self.make_manifest(
            configuration=base_configuration("optimized", threads=4)
        )
        optimized["provenance"]["configuration"][
            "generation_settings"
        ]["max_tokens"] = 128
        optimized["provenance"]["configuration_hash"] = (
            self.builder.build(
                execution_class=LOCAL_CPU_EXECUTION,
                measurement_status="MEASURED",
                result_source="unit_test",
                model_name="demo.gguf",
                model_format="GGUF",
                configuration=optimized["provenance"][
                    "configuration"
                ]
            )["configuration_hash"]
        )

        validation = self.validator.validate_pair(baseline, optimized)

        self.assertFalse(validation["valid"])
        self.assertTrue(any(
            "Configuration mismatch" in reason
            for reason in validation["reasons"]
        ))

    def test_report_preserves_original_metadata_and_saves(self):
        baseline = self.make_manifest()
        optimized = self.make_manifest(
            configuration=base_configuration("optimized", threads=4)
        )
        original_baseline = deepcopy(baseline)

        report = self.validator.build_report(baseline, optimized)

        self.assertTrue(report["success"])
        self.assertEqual(
            report["status"],
            "REPRODUCIBILITY_VALID"
        )
        self.assertEqual(
            report["original_metadata"]["baseline"],
            original_baseline
        )

        with tempfile.TemporaryDirectory() as directory:
            path = self.validator.save_report(report, Path(directory))

            self.assertTrue(path.is_file())
            self.assertEqual(report["saved_path"], str(path))


if __name__ == "__main__":
    unittest.main()
