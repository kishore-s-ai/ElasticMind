import unittest

from engine.models.model_catalog import ModelCatalog


class BlockedPreflight:
    def check(self, model_path=None, expected_download_gb=0.0):
        return {
            "allowed": False,
            "action": "BLOCK_MODEL_DOWNLOAD",
            "reasons": ["RAM too low"],
            "expected_download_gb": expected_download_gb
        }


class TestModelCatalog(unittest.TestCase):
    def setUp(self):
        self.catalog = ModelCatalog()

    def test_recommended_candidate_is_available(self):
        candidate = self.catalog.recommended_download()

        self.assertIsNotNone(candidate)
        self.assertEqual(candidate["quantization"], "Q4_K_M")
        self.assertEqual(candidate["license"], "apache-2.0")
        self.assertGreater(candidate["reported_size_gb"], 0)

    def test_quality_is_explicitly_unmeasured(self):
        candidate = self.catalog.get_candidate(
            "smollm2_360m_q4_k_m"
        )

        self.assertIsNone(candidate["measured_quality_retention"])
        self.assertEqual(
            candidate["quality_estimate_source"],
            "NOT MEASURED"
        )

    def test_optimizer_configurations_do_not_invent_quality(self):
        configurations = self.catalog.to_optimizer_configurations()

        self.assertEqual(len(configurations), 3)

        for config in configurations:
            self.assertEqual(config["quality_retention_estimate"], 0)
            self.assertIsNone(config["measured_quality_retention"])

    def test_unknown_candidate_rejected(self):
        with self.assertRaises(ValueError):
            self.catalog.to_optimizer_configurations(
                ["unknown_model"]
            )

    def test_download_preflight_respects_blocking_decision(self):
        result = self.catalog.preflight_recommended_download(
            BlockedPreflight()
        )

        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "BLOCK_MODEL_DOWNLOAD")


if __name__ == "__main__":
    unittest.main()
