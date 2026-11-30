
import unittest

from engine.scheduler.execution_scheduler import (
    AdaptiveExecutionScheduler
)


class TestAdaptiveExecutionScheduler(unittest.TestCase):

    def setUp(self):
        self.scheduler = AdaptiveExecutionScheduler(
            max_cpu_threads=4,
            safety_reserve_gb=0.5
        )

    def test_creates_cpu_execution_plan(self):
        result = self.scheduler.create_execution_plan(
            logical_cores=8,
            available_memory_gb=2.0,
            estimated_required_memory_gb=1.0
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["backend"], "CPU")
        self.assertEqual(result["cpu_threads"], 4)
        self.assertFalse(result["gpu_offload"])

    def test_limits_cpu_threads(self):
        result = self.scheduler.create_execution_plan(
            logical_cores=2,
            available_memory_gb=2.0,
            estimated_required_memory_gb=1.0
        )

        self.assertEqual(result["cpu_threads"], 2)

    def test_rejects_insufficient_memory(self):
        result = self.scheduler.create_execution_plan(
            logical_cores=8,
            available_memory_gb=1.0,
            estimated_required_memory_gb=0.8
        )

        self.assertFalse(result["success"])
        self.assertIsNone(result["backend"])

    def test_accepts_exact_memory_budget(self):
        result = self.scheduler.create_execution_plan(
            logical_cores=8,
            available_memory_gb=1.5,
            estimated_required_memory_gb=1.0
        )

        self.assertTrue(result["success"])

    def test_batch_size_is_one(self):
        result = self.scheduler.create_execution_plan(
            logical_cores=8,
            available_memory_gb=2.0,
            estimated_required_memory_gb=1.0
        )

        self.assertEqual(result["batch_size"], 1)

    def test_rejects_invalid_logical_cores(self):
        for cores in (0, -1, 2.5, True):
            with self.subTest(cores=cores):
                with self.assertRaises(ValueError):
                    self.scheduler.create_execution_plan(
                        logical_cores=cores,
                        available_memory_gb=2.0,
                        estimated_required_memory_gb=1.0
                    )

    def test_rejects_invalid_memory_values(self):
        invalid_values = (-1, float("nan"), float("inf"), True)

        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.scheduler.create_execution_plan(
                        logical_cores=8,
                        available_memory_gb=value,
                        estimated_required_memory_gb=1.0
                    )

    def test_rejects_invalid_required_memory(self):
        with self.assertRaises(ValueError):
            self.scheduler.create_execution_plan(
                logical_cores=8,
                available_memory_gb=2.0,
                estimated_required_memory_gb=-1
            )

    def test_rejects_invalid_scheduler_settings(self):
        with self.assertRaises(ValueError):
            AdaptiveExecutionScheduler(max_cpu_threads=0)

        with self.assertRaises(ValueError):
            AdaptiveExecutionScheduler(safety_reserve_gb=-1)


if __name__ == "__main__":
    unittest.main()
