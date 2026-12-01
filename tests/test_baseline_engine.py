
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

from engine.inference.baseline_engine import BaselineInferenceEngine
from engine.inference.runtime_monitor import NullRuntimeMonitor


class TestBaselineInferenceEngine(unittest.TestCase):

    def setUp(self):
        self.model_path = Path("models/test-model.gguf")

    @patch("engine.inference.baseline_engine.shutil.which")
    def test_runtime_not_found(self, mock_which):
        mock_which.return_value = None
        with self.assertRaises(FileNotFoundError):
            BaselineInferenceEngine(self.model_path)

    @patch("engine.inference.baseline_engine.shutil.which")
    def test_model_not_found(self, mock_which):
        mock_which.return_value = "llama-cli"
        with self.assertRaises(FileNotFoundError):
            BaselineInferenceEngine(self.model_path)

    @patch("engine.inference.baseline_engine.shutil.which")
    def test_invalid_model_extension(self, mock_which):
        mock_which.return_value = "llama-cli"
        with patch.object(Path, "is_file", return_value=True):
            with self.assertRaises(ValueError):
                BaselineInferenceEngine("models/test-model.bin")

    def create_engine(self):
        engine = BaselineInferenceEngine.__new__(
            BaselineInferenceEngine
        )
        engine.model_path = self.model_path
        engine.llama_cli_path = "llama-cli"
        engine.runtime_monitor_factory = NullRuntimeMonitor
        return engine

    def test_empty_prompt_rejected(self):
        with self.assertRaises(ValueError):
            self.create_engine().run("")

    def test_invalid_context_rejected(self):
        with self.assertRaises(ValueError):
            self.create_engine().run("Hello", context_size=64)

    def test_invalid_token_count_rejected(self):
        with self.assertRaises(ValueError):
            self.create_engine().run("Hello", max_tokens=0)

    def test_invalid_thread_count_rejected(self):
        with self.assertRaises(ValueError):
            self.create_engine().run("Hello", threads=0)

    @patch("engine.inference.baseline_engine.subprocess.Popen")
    def test_monitor_start_failure_propagates_without_stopping(self, mock_popen):
        monitor = MagicMock()
        monitor.start.side_effect = RuntimeError("monitor failed to start")
        engine = self.create_engine()
        engine.runtime_monitor_factory = lambda: monitor

        with self.assertRaises(RuntimeError):
            engine.run("Hello", max_tokens=4)

        monitor.start.assert_called_once_with()
        monitor.stop.assert_not_called()
        mock_popen.assert_not_called()

    @patch("engine.inference.baseline_engine.subprocess.Popen")
    def test_cpu_inference_command(self, mock_popen):
        engine = self.create_engine()

        process = MagicMock()
        process.pid = 1234
        process.returncode = 0
        process.communicate.return_value = (
            "Test response",
            "prompt eval time = 10 ms\n"
            "eval time = 20 ms / 4 tokens"
        )
        mock_popen.return_value = process

        result = engine.run("Hello", context_size=512,
                            max_tokens=4, threads=2)

        command = mock_popen.call_args[0][0]

        self.assertIn("--n-gpu-layers", command)
        self.assertIn("0", command)
        self.assertEqual(result["backend"], "CPU")
        self.assertEqual(result["success"], True)
        self.assertEqual(result["generated_tokens"], 4)
        self.assertEqual(result["tokens_per_second"], 200.0)
        self.assertIsNone(result["model_load_ms"])

    @patch("engine.inference.baseline_engine.subprocess.Popen")
    def test_model_load_time_parsed_when_reported(self, mock_popen):
        engine = self.create_engine()

        process = MagicMock()
        process.pid = 1234
        process.returncode = 0
        process.communicate.return_value = (
            "Test response",
            "load time = 125.5 ms\n"
            "prompt eval time = 10 ms\n"
            "eval time = 20 ms / 4 tokens"
        )
        mock_popen.return_value = process

        result = engine.run("Hello", max_tokens=4)

        self.assertEqual(result["model_load_ms"], 125.5)

    @patch("engine.inference.baseline_engine.subprocess.Popen")
    def test_generation_flags_and_runtime_metrics(self, mock_popen):
        engine = self.create_engine()

        process = MagicMock()
        process.pid = 1234
        process.returncode = 0
        process.communicate.return_value = (
            "Test response",
            "eval time = 20 ms / 4 tokens"
        )
        mock_popen.return_value = process

        result = engine.run(
            "Hello",
            max_tokens=4,
            temperature=0.0,
            seed=42
        )

        command = mock_popen.call_args[0][0]

        self.assertIn("--temp", command)
        self.assertIn("0.0", command)
        self.assertIn("--seed", command)
        self.assertIn("42", command)
        self.assertEqual(
            result["runtime"]["measurement_type"],
            "null_runtime_monitor"
        )


    @patch("engine.inference.baseline_engine.subprocess.Popen")
    def test_result_records_reproducibility_metadata(self, mock_popen):
        engine = self.create_engine()
        engine.model_filename = self.model_path.name
        engine.model_size_bytes = 4096
        engine.model_sha256 = "c" * 64
        engine.llama_cpp_version = "llama.cpp test-version"

        process = MagicMock()
        process.pid = 1234
        process.returncode = 0
        process.communicate.return_value = (
            "Test response",
            "prompt eval time = 10 ms / 5 tokens (500 tokens/s)\n"
            "eval time = 20 ms / 4 tokens (200 tokens/s)"
        )
        mock_popen.return_value = process

        result = engine.run(
            "Hello",
            context_size=512,
            max_tokens=4,
            threads=2,
            temperature=0.0,
            seed=42,
        )

        self.assertEqual(result["measurement_status"], "MEASURED")
        self.assertEqual(result["model_filename"], "test-model.gguf")
        self.assertEqual(result["model_size_bytes"], 4096)
        self.assertEqual(result["model_sha256"], "c" * 64)
        self.assertEqual(result["llama_cpp_version"], "llama.cpp test-version")
        self.assertEqual(
            result["reproducibility"]["prompt"],
            "Hello",
        )
        self.assertEqual(
            result["reproducibility"]["generation_settings"],
            {
                "context_size": 512,
                "max_tokens": 4,
                "temperature": 0.0,
                "seed": 42,
            },
        )
        self.assertEqual(
            result["prompt_tokens_per_second"],
            500.0,
        )
        self.assertEqual(
            result["generation_tokens_per_second"],
            200.0,
        )
        self.assertEqual(
            result["tokens_per_second_measurement"],
            "REPORTED_BY_LLAMA_CPP",
        )


if __name__ == "__main__":
    unittest.main()
