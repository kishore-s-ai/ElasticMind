
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from engine.optimizer.feasibility import ResourceFeasibilityEngine


class TestResourceFeasibilityEngine(unittest.TestCase):

    def setUp(self):
        self.engine = ResourceFeasibilityEngine(
            safety_reserve_gb=0.5
        )

    @patch(
        "engine.optimizer.feasibility.psutil.virtual_memory"
    )
    def test_memory_budget_calculation(self, mock_memory):

        mock_memory.return_value = SimpleNamespace(
            total=8 * (1024 ** 3),
            available=2 * (1024 ** 3)
        )

        result = self.engine.get_memory_budget()

        self.assertEqual(result["total_ram_gb"], 8.0)
        self.assertEqual(result["available_ram_gb"], 2.0)
        self.assertEqual(result["usable_budget_gb"], 1.5)

    def test_model_is_feasible(self):

        with patch.object(
            self.engine,
            "get_memory_budget",
            return_value={"usable_budget_gb": 1.0}
        ):
            result = self.engine.evaluate(
                model_size_gb=0.25,
                kv_cache_gb=0.1,
                runtime_overhead_gb=0.2
            )

        self.assertEqual(result["status"], "FEASIBLE")
        self.assertEqual(
            result["estimated_required_memory_gb"], 0.6
        )

    def test_model_is_not_feasible(self):

        with patch.object(
            self.engine,
            "get_memory_budget",
            return_value={"usable_budget_gb": 0.5}
        ):
            result = self.engine.evaluate(
                model_size_gb=0.25,
                kv_cache_gb=0.1,
                runtime_overhead_gb=0.2
            )

        self.assertEqual(result["status"], "NOT FEASIBLE")

    def test_model_at_exact_budget_is_feasible(self):

        with patch.object(
            self.engine,
            "get_memory_budget",
            return_value={"usable_budget_gb": 0.6}
        ):
            result = self.engine.evaluate(
                model_size_gb=0.25,
                kv_cache_gb=0.1,
                runtime_overhead_gb=0.2
            )

        self.assertEqual(result["status"], "FEASIBLE")

    def test_result_is_marked_as_estimate(self):

        with patch.object(
            self.engine,
            "get_memory_budget",
            return_value={"usable_budget_gb": 1.0}
        ):
            result = self.engine.evaluate(
                model_size_gb=0.25,
                kv_cache_gb=0.1,
                runtime_overhead_gb=0.2
            )

        self.assertTrue(result["estimate_only"])


if __name__ == "__main__":
    unittest.main()
