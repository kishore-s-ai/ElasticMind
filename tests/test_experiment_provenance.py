import tempfile
import unittest
from pathlib import Path

from engine.evaluation.execution_labels import (
    LOCAL_CPU_EXECUTION,
    MOCK_TEST
)
from engine.experiments.provenance import (
    ExperimentProvenanceBuilder,
    hash_configuration
)


class TestExperimentProvenanceBuilder(unittest.TestCase):

    def setUp(self):
        self.builder = ExperimentProvenanceBuilder()

    def test_build_contains_required_provenance_fields(self):
        provenance = self.builder.build(
            execution_class=LOCAL_CPU_EXECUTION,
            measurement_status="MEASURED",
            result_source="unit_test",
            model_name="demo.gguf",
            model_format="GGUF",
            configuration={"name": "baseline"},
            environment={"backend": "CPU"},
            dataset_id="evaluation_set_v1",
            dataset_version="1.0"
        )

        self.assertTrue(provenance["experiment_id"].startswith("exp_"))
        self.assertTrue(provenance["created_at_utc"])
        self.assertEqual(
            provenance["execution_class"],
            LOCAL_CPU_EXECUTION
        )
        self.assertEqual(
            provenance["execution_label"],
            LOCAL_CPU_EXECUTION
        )
        self.assertEqual(provenance["model"]["name"], "demo.gguf")
        self.assertEqual(provenance["model"]["format"], "GGUF")
        self.assertTrue(provenance["hardware_metadata"])
        self.assertTrue(provenance["runtime_metadata"])
        self.assertEqual(
            provenance["dataset"]["dataset_id"],
            "evaluation_set_v1"
        )
        self.assertTrue(provenance["result_provenance"]["is_measured"])

    def test_experiment_ids_are_unique(self):
        kwargs = {
            "execution_class": MOCK_TEST,
            "measurement_status": "MOCKED",
            "result_source": "unit_test",
            "model_name": "demo.gguf",
            "model_format": "GGUF",
            "configuration": {"name": "mock"}
        }

        first = self.builder.build(**kwargs)
        second = self.builder.build(**kwargs)

        self.assertNotEqual(
            first["experiment_id"],
            second["experiment_id"]
        )

    def test_configuration_hash_changes_with_configuration(self):
        first = {"threads": 2}
        second = {"threads": 4}

        self.assertNotEqual(
            hash_configuration(first),
            hash_configuration(second)
        )

    def test_model_hash_is_computed_when_file_exists(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "demo.gguf"
            model_path.write_bytes(b"elasticmind-model-bytes")

            provenance = self.builder.build(
                execution_class=LOCAL_CPU_EXECUTION,
                measurement_status="MEASURED",
                result_source="unit_test",
                model_name=model_path.name,
                model_path=model_path,
                configuration={}
            )

            self.assertEqual(
                provenance["model"]["hash_status"],
                "available"
            )
            self.assertEqual(len(provenance["model"]["hash"]), 64)

    def test_invalid_execution_class_rejected(self):
        with self.assertRaises(ValueError):
            self.builder.build(
                execution_class="UNKNOWN",
                measurement_status="MEASURED",
                result_source="unit_test",
                model_name="demo.gguf"
            )

    def test_invalid_measurement_status_rejected(self):
        with self.assertRaises(ValueError):
            self.builder.build(
                execution_class=LOCAL_CPU_EXECUTION,
                measurement_status="MEASURED_BY_ASSUMPTION",
                result_source="unit_test",
                model_name="demo.gguf"
            )

    def test_original_metadata_is_preserved(self):
        provenance = self.builder.build(
            execution_class=MOCK_TEST,
            measurement_status="MOCKED",
            result_source="unit_test",
            model_name="demo.gguf",
            model_format="GGUF",
            configuration={},
            original_metadata={"prompt": "Hello", "seed": 42}
        )

        self.assertEqual(
            provenance["original_metadata"]["prompt"],
            "Hello"
        )
        self.assertEqual(
            provenance["original_metadata"]["seed"],
            42
        )


if __name__ == "__main__":
    unittest.main()
