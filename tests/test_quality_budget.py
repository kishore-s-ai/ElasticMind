
import unittest

from engine.evaluation.quality_budget import QualityBudgetController
from engine.optimizer.configuration_optimizer import (
    AdaptiveConfigurationOptimizer
)


class FakeFeasibilityEngine:

    def __init__(self, budget=1.0):
        self.budget = budget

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

        feasible = required <= self.budget + 1e-9

        return {
            "estimated_required_memory_gb": round(required, 2),
            "available_memory_budget_gb": self.budget,
            "status": "FEASIBLE" if feasible else "NOT FEASIBLE"
        }


class TestQualityBudgetController(unittest.TestCase):

    def setUp(self):
        optimizer = AdaptiveConfigurationOptimizer()
        optimizer.feasibility_engine = FakeFeasibilityEngine(1.0)

        self.controller = QualityBudgetController(optimizer)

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
                "quality_retention_estimate": 92
            },
            {
                "name": "High Quality",
                "model_size_gb": 0.30,
                "kv_cache_gb": 0.10,
                "runtime_overhead_gb": 0.20,
                "quality_retention_estimate": 96
            }
        ]

    def test_rejects_configuration_below_quality_floor(self):
        result = self.controller.select(
            self.sample_configurations(),
            minimum_quality_retention=90
        )

        rejected_names = [
            item["name"]
            for item in result["rejected_configurations"]
        ]

        self.assertIn("Compact", rejected_names)

    def test_selects_highest_quality_configuration(self):
        result = self.controller.select(
            self.sample_configurations(),
            minimum_quality_retention=90
        )

        self.assertEqual(
            result["selected_configuration"]["name"],
            "High Quality"
        )

    def test_rejects_configuration_exceeding_memory(self):
        self.controller.optimizer.feasibility_engine = (
            FakeFeasibilityEngine(0.2)
        )

        result = self.controller.select(
            self.sample_configurations(),
            minimum_quality_retention=80
        )

        self.assertIsNone(result["selected_configuration"])

        rejected = {
            item["name"]: item["reason"]
            for item in result["rejected_configurations"]
        }

        self.assertIn("Compact", rejected)
        self.assertIn("Memory", rejected["Compact"])

    def test_rejects_all_when_quality_floor_is_too_high(self):
        result = self.controller.select(
            self.sample_configurations(),
            minimum_quality_retention=99
        )

        self.assertEqual(
            len(result["accepted_configurations"]),
            0
        )

        self.assertIsNone(result["selected_configuration"])

    def test_rejects_invalid_quality_floor(self):
        with self.assertRaises(ValueError):
            self.controller.select(
                self.sample_configurations(),
                minimum_quality_retention=110
            )


if __name__ == "__main__":
    unittest.main()
