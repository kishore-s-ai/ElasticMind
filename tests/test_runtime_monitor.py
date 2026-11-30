import unittest
from types import SimpleNamespace
from unittest.mock import patch

from engine.inference.runtime_monitor import (
    NullRuntimeMonitor,
    SystemRuntimeMonitor
)


class TestRuntimeMonitor(unittest.TestCase):

    def test_null_runtime_monitor_records_lifecycle(self):
        monitor = NullRuntimeMonitor()

        monitor.start()
        result = monitor.stop()

        self.assertTrue(monitor.started)
        self.assertTrue(monitor.stopped)
        self.assertEqual(
            result["measurement_type"],
            "null_runtime_monitor"
        )

    def test_system_runtime_monitor_rejects_invalid_interval(self):
        with self.assertRaises(ValueError):
            SystemRuntimeMonitor(interval_seconds=0)

    def test_system_runtime_monitor_summary_handles_no_samples(self):
        summary = SystemRuntimeMonitor().summary()

        self.assertEqual(summary["sample_count"], 0)
        self.assertIsNone(summary["cpu_usage_percent_average"])
        self.assertIsNone(summary["available_ram_gb_minimum"])

    @patch("engine.inference.runtime_monitor.psutil.cpu_percent")
    @patch("engine.inference.runtime_monitor.psutil.virtual_memory")
    def test_system_runtime_monitor_captures_measured_sample(
        self,
        mock_virtual_memory,
        mock_cpu_percent
    ):
        mock_cpu_percent.return_value = 15.5
        mock_virtual_memory.return_value = SimpleNamespace(
            available=int(1.25 * 1024 ** 3),
            used=int(5.75 * 1024 ** 3),
            percent=82.1
        )

        monitor = SystemRuntimeMonitor()
        sample = monitor.capture_sample()
        summary = monitor.summary()

        self.assertEqual(sample["cpu_usage_percent"], 15.5)
        self.assertEqual(sample["available_ram_gb"], 1.25)
        self.assertEqual(summary["sample_count"], 1)
        self.assertEqual(summary["cpu_usage_percent_average"], 15.5)
        self.assertEqual(summary["available_ram_gb_minimum"], 1.25)
        self.assertEqual(summary["used_ram_gb_maximum"], 5.75)
        self.assertEqual(summary["used_ram_percent_maximum"], 82.1)


if __name__ == "__main__":
    unittest.main()
