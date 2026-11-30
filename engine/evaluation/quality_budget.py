
from engine.optimizer.configuration_optimizer import (
    AdaptiveConfigurationOptimizer
)


class QualityBudgetController:

    def __init__(self, optimizer=None):
        self.optimizer = (
            optimizer or AdaptiveConfigurationOptimizer()
        )

    def select(
        self,
        configurations,
        minimum_quality_retention=90
    ):

        if not isinstance(minimum_quality_retention, (int, float)):
            raise TypeError("Minimum quality must be numeric.")

        if not 0 <= minimum_quality_retention <= 100:
            raise ValueError("Minimum quality must be between 0 and 100.")

        result = self.optimizer.optimize(configurations)

        accepted = []
        rejected = []

        for config in result["evaluated_configurations"]:

            if config["status"] != "FEASIBLE":
                reason = "Memory requirement exceeds available budget."

            elif (
                config["quality_retention_estimate"]
                < minimum_quality_retention
            ):
                reason = "Quality is below the required quality floor."

            else:
                accepted.append(config)
                continue

            rejected.append({
                "name": config["name"],
                "reason": reason
            })

        accepted.sort(
            key=lambda item: (
                -item["quality_retention_estimate"],
                item["estimated_required_memory_gb"]
            )
        )

        selected = accepted[0] if accepted else None

        return {
            "minimum_quality_retention": minimum_quality_retention,
            "accepted_configurations": accepted,
            "rejected_configurations": rejected,
            "selected_configuration": selected,
            "status": (
                "QUALITY BUDGET SATISFIED"
                if selected
                else "NO CONFIGURATION MEETS QUALITY AND MEMORY BUDGETS"
            ),
            "estimate_only": True
        }


if __name__ == "__main__":

    controller = QualityBudgetController()

    configurations = [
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
            "quality_retention_estimate": 92
        },
        {
            "name": "High Quality Profile",
            "model_size_gb": 0.30,
            "kv_cache_gb": 0.10,
            "runtime_overhead_gb": 0.20,
            "quality_retention_estimate": 96
        }
    ]

    result = controller.select(
        configurations,
        minimum_quality_retention=90
    )

    print("\n========== ELASTICMIND ==========")
    print("       QUALITY BUDGET CONTROLLER")
    print("=================================")

    print(
        "\nMinimum quality required:",
        result["minimum_quality_retention"], "%"
    )

    print("\nAccepted configurations:")
    for item in result["accepted_configurations"]:
        print(
            f"{item['name']} | "
            f"Quality: {item['quality_retention_estimate']}%"
        )

    print("\nRejected configurations:")
    for item in result["rejected_configurations"]:
        print(f"{item['name']} | {item['reason']}")

    print("\nFinal status:", result["status"])

    if result["selected_configuration"]:
        print(
            "Selected:",
            result["selected_configuration"]["name"]
        )

    print("\nQuality values are hypothetical, not measured.")
