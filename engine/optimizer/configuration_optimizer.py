
import sys
from pathlib import Path

# Add ElasticMind project root to Python import path.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from engine.optimizer.feasibility import ResourceFeasibilityEngine


class AdaptiveConfigurationOptimizer:

    def __init__(self):
        self.feasibility_engine = ResourceFeasibilityEngine()

    def optimize(self, configurations):

        evaluated = []

        for config in configurations:

            result = self.feasibility_engine.evaluate(
                model_size_gb=config["model_size_gb"],
                kv_cache_gb=config["kv_cache_gb"],
                runtime_overhead_gb=config["runtime_overhead_gb"]
            )

            quality = config["quality_retention_estimate"]

            evaluated.append({
                "name": config["name"],
                "quality_retention_estimate": quality,
                "estimated_required_memory_gb":
                    result["estimated_required_memory_gb"],
                "status": result["status"],
                "estimate_only": True
            })

        feasible = [
            item for item in evaluated
            if item["status"] == "FEASIBLE"
        ]

        feasible.sort(
            key=lambda item: (
                -item["quality_retention_estimate"],
                item["estimated_required_memory_gb"]
            )
        )

        selected = feasible[0] if feasible else None

        return {
            "evaluated_configurations": evaluated,
            "feasible_count": len(feasible),
            "selected_configuration": selected,
            "status": (
                "CONFIGURATION SELECTED"
                if selected else "NO FEASIBLE CONFIGURATION"
            )
        }

    def display_report(self, configurations):

        result = self.optimize(configurations)

        print("\n========== ELASTICMIND ==========")
        print(" ADAPTIVE CONFIGURATION OPTIMIZER")
        print("=================================")

        for item in result["evaluated_configurations"]:
            print(f"\nName: {item['name']}")
            print(
                f"Quality estimate: "
                f"{item['quality_retention_estimate']}%"
            )
            print(
                f"Memory estimate: "
                f"{item['estimated_required_memory_gb']} GB"
            )
            print(f"Status: {item['status']}")

        print("\nOPTIMIZATION RESULT")
        print(f"Feasible: {result['feasible_count']}")
        print(f"Status: {result['status']}")

        if result["selected_configuration"]:
            print(
                "Selected: "
                + result["selected_configuration"]["name"]
            )

        print("\nQuality values are hypothetical, not measured.")


if __name__ == "__main__":

    optimizer = AdaptiveConfigurationOptimizer()

    sample_configurations = [
        {
            "name": "Compact Profile",
            "model_size_gb": 0.10,
            "kv_cache_gb": 0.05,
            "runtime_overhead_gb": 0.10,
            "quality_retention_estimate": 85
        },
        {
            "name": "Balanced Profile",
            "model_size_gb": 0.15,
            "kv_cache_gb": 0.05,
            "runtime_overhead_gb": 0.10,
            "quality_retention_estimate": 90
        },
        {
            "name": "High Quality Profile",
            "model_size_gb": 0.30,
            "kv_cache_gb": 0.10,
            "runtime_overhead_gb": 0.20,
            "quality_retention_estimate": 95
        }
    ]

    optimizer.display_report(sample_configurations)
