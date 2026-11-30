
import psutil
import json


class ResourceFeasibilityEngine:

    def __init__(self, safety_reserve_gb=0.5):
        self.safety_reserve_gb = safety_reserve_gb

    def get_memory_budget(self):
        memory = psutil.virtual_memory()

        available_gb = memory.available / (1024 ** 3)

        usable_budget = max(
            0,
            available_gb - self.safety_reserve_gb
        )

        return {
            "total_ram_gb": round(memory.total / (1024 ** 3), 2),
            "available_ram_gb": round(available_gb, 2),
            "safety_reserve_gb": self.safety_reserve_gb,
            "usable_budget_gb": usable_budget
        }

    def evaluate(
        self,
        model_size_gb,
        kv_cache_gb=0.5,
        runtime_overhead_gb=0.5
    ):
        memory = self.get_memory_budget()

        estimated_weight_memory = model_size_gb * 1.2

        required_memory = (
            estimated_weight_memory
            + kv_cache_gb
            + runtime_overhead_gb
        )

        tolerance_gb = 1e-9

        feasible = (
            required_memory
            <= memory["usable_budget_gb"] + tolerance_gb
        )

        return {
            "model_size_gb": model_size_gb,
            "estimated_weight_memory_gb": round(
                estimated_weight_memory, 2
            ),
            "kv_cache_budget_gb": kv_cache_gb,
            "runtime_overhead_gb": runtime_overhead_gb,
            "estimated_required_memory_gb": round(
                required_memory, 2
            ),
            "available_memory_budget_gb": round(
                memory["usable_budget_gb"], 2
            ),
            "status": "FEASIBLE" if feasible else "NOT FEASIBLE",
            "reason": (
                "Estimated memory requirement fits the budget."
                if feasible
                else "Estimated memory requirement exceeds the budget."
            ),
            "estimate_only": True
        }

    def display_report(self):
        hardware = self.get_memory_budget()

        result = self.evaluate(
            model_size_gb=0.25,
            kv_cache_gb=0.1,
            runtime_overhead_gb=0.2
        )

        print("\n========== ELASTICMIND ==========")
        print("     RESOURCE FEASIBILITY ENGINE")
        print("=================================")

        print("\nSYSTEM MEMORY:")
        print(json.dumps(hardware, indent=4))

        print("\nHYPOTHETICAL MODEL TEST:")
        print(json.dumps(result, indent=4))

        print("\nFeasibility analysis completed.")


if __name__ == "__main__":
    engine = ResourceFeasibilityEngine()
    engine.display_report()
