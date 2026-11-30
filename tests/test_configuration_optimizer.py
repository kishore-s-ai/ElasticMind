
import unittest

from engine.optimizer.configuration_optimizer import (
    AdaptiveConfigurationOptimizer
)


class FakeFeasibilityEngine:

    def __init__(self, available_budget=1.0):
        self.available_budget = available_budget

    def evaluate(
        self,
        model_size_gb,
        kv_cache_gb=0.5,
        runtime_overhead_gb=0.5
    ):
        required = (
            model_size_gb * 1.2
            + kv_cache_gb
            + runtime_overhead_gb
        )

        feasible = required <= self.available_budget + 1e-9

        return {
            "estimated_required_memory_gb": round(required, 2),
            "available_memory_budget_gb": self.available_budget,
            "status": "FEASIBLE" if feasible else "NOT FEASIBLE",
            "estimate_only": True
        }


class TestAdaptiveConfigurationOptimizer(unittest.TestCase):

    def setUp(self):
        self.optimizer = AdaptiveConfigurationOptimizer()
        self.optimizer.feasibility_engine = FakeFeasibilityEngine(1.0)

    def sample_configurations(self):
        return [
            {
                "name": "Compact",
                "model_size_gb": 0.10,
                "kv_cache_gb": 0.05,
                "runtime_overhead_gb": 0.10,
                "quality_retention_estimate": 85
            },
            {
                "name": "Balanced",
                "model_size_gb": 0.15,
                "kv_cache_gb": 0.05,
                "runtime_overhead_gb": 0.10,
                "quality_retention_estimate": 90
            },
            {
                "name": "High Quality",
                "model_size_gb": 0.30,
                "kv_cache_gb": 0.10,
                "runtime_overhead_gb": 0.20,
                "quality_retention_estimate": 95
            }
        ]

    def test_selects_highest_quality_feasible_configuration(self):
        result = self.optimizer.optimize(
            self.sample_configurations()
        )

        self.assertEqual(
            result["selected_configuration"]["name"],
            "High Quality"
        )

    def test_returns_no_selection_when_none_feasible(self):
        self.optimizer.feasibility_engine = FakeFeasibilityEngine(0.1)

        result = self.optimizer.optimize(
            self.sample_configurations()
        )

        self.assertIsNone(result["selected_configuration"])
        self.assertEqual(result["feasible_count"], 0)

    def test_prefers_lower_memory_when_quality_is_equal(self):
        configs = [
            {
                "name": "Larger",
                "model_size_gb": 0.20,
                "kv_cache_gb": 0.05,
                "runtime_overhead_gb": 0.10,
                "quality_retention_estimate": 90
            },
            {
                "name": "Smaller",
                "model_size_gb": 0.10,
                "kv_cache_gb": 0.05,
                "runtime_overhead_gb": 0.10,
                "quality_retention_estimate": 90
            }
        ]

        result = self.optimizer.optimize(configs)

        self.assertEqual(
            result["selected_configuration"]["name"],
            "Smaller"
        )

    def test_quality_estimate_is_preserved(self):
        result = self.optimizer.optimize(
            self.sample_configurations()
        )

        self.assertEqual(
            result["selected_configuration"][
                "quality_retention_estimate"
            ],
            95
        )


if __name__ == "__main__":
    unittest.main()
