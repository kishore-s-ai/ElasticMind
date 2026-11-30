import json
import tempfile
import unittest
from pathlib import Path

from engine.cloud.cloud_experiment_adapter import CloudExperimentAdapter
from engine.evaluation.execution_labels import (
    CLOUD_EXECUTION,
    ESTIMATED_RESULT
)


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
