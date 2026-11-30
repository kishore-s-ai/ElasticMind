import tempfile
import unittest
from pathlib import Path

from engine.inference.preflight import InferencePreflight


class StubPreflight(InferencePreflight):
    def __init__(self, available_gb, free_disk_gb):
        super().__init__(
            required_available_ram_gb=2.0,
            safety_reserve_gb=0.5,
            minimum_free_disk_gb=1.0
        )
        self.available_gb = available_gb
        self.free_disk_gb = free_disk_gb

    def get_memory_snapshot(self):
        return {
            "total_ram_gb": 7.24,
            "available_ram_gb": self.available_gb,
            "used_percent": 0.0,
            "required_available_ram_gb": 2.0,
            "safety_reserve_gb": 0.5,
            "usable_after_reserve_gb": max(
                0.0,
                self.available_gb - 0.5
            ),
            "meets_ram_target": self.available_gb >= 2.0,
            "measurement_type": "stub_snapshot"
        }

    def get_disk_snapshot(self):
        return {
            "path": "stub",
            "total_gb": 100.0,
            "free_gb": self.free_disk_gb,
            "minimum_free_disk_gb": 1.0,
            "measurement_type": "stub_snapshot"
        }


class TestInferencePreflight(unittest.TestCase):
    def test_blocks_when_ram_is_below_target(self):
        result = StubPreflight(0.67, 13.0).check()

        self.assertFalse(result["allowed"])
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(result["action"], "BLOCK_INFERENCE")
        self.assertTrue(any("RAM" in item for item in result["reasons"]))

    def test_allows_when_ram_and_disk_are_sufficient(self):
        result = StubPreflight(3.0, 13.0).check()

        self.assertTrue(result["allowed"])
        self.assertEqual(result["status"], "READY")
        self.assertEqual(result["action"], "ALLOW_INFERENCE")

    def test_checks_model_file_extension_and_size(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "test.gguf"
            model_path.write_bytes(b"0" * 1024)

            result = StubPreflight(3.0, 13.0).check(model_path)

            self.assertTrue(result["allowed"])
            self.assertTrue(result["model_file"]["exists"])
            self.assertEqual(result["model_file"]["suffix"], ".gguf")
            self.assertGreater(result["model_file"]["size_gb"], 0)

    def test_blocks_non_gguf_model(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "test.bin"
            model_path.write_bytes(b"0")

            result = StubPreflight(3.0, 13.0).check(model_path)

            self.assertFalse(result["allowed"])
            self.assertTrue(any("gguf" in item for item in result["reasons"]))

    def test_blocks_download_when_disk_is_insufficient(self):
        result = StubPreflight(3.0, 0.5).check(
            expected_download_gb=1.0
        )

        self.assertFalse(result["allowed"])
        self.assertEqual(result["action"], "BLOCK_MODEL_DOWNLOAD")

    def test_download_action_when_disk_is_sufficient(self):
        result = StubPreflight(3.0, 13.0).check(
            expected_download_gb=0.3
        )

        self.assertTrue(result["allowed"])
        self.assertEqual(result["action"], "ALLOW_MODEL_DOWNLOAD")

    def test_invalid_required_ram_rejected(self):
        with self.assertRaises(ValueError):
            InferencePreflight(required_available_ram_gb=0)

    def test_invalid_download_size_rejected(self):
        with self.assertRaises(ValueError):
            StubPreflight(3.0, 13.0).check(expected_download_gb=-1)


if __name__ == "__main__":
    unittest.main()
