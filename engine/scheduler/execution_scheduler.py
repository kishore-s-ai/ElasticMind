
import math


class AdaptiveExecutionScheduler:

    def __init__(self, max_cpu_threads=4, safety_reserve_gb=0.5):
        if not isinstance(max_cpu_threads, int) or max_cpu_threads < 1:
            raise ValueError("max_cpu_threads must be a positive integer.")

        if (
            isinstance(safety_reserve_gb, bool)
            or not isinstance(safety_reserve_gb, (int, float))
            or not math.isfinite(safety_reserve_gb)
            or safety_reserve_gb < 0
        ):
            raise ValueError("safety_reserve_gb must be non-negative.")

        self.max_cpu_threads = max_cpu_threads
        self.safety_reserve_gb = float(safety_reserve_gb)

    def create_execution_plan(
        self,
        logical_cores,
        available_memory_gb,
        estimated_required_memory_gb
    ):

        if (
            isinstance(logical_cores, bool)
            or not isinstance(logical_cores, int)
            or logical_cores < 1
        ):
            raise ValueError("logical_cores must be a positive integer.")

        for name, value in (
            ("available_memory_gb", available_memory_gb),
            ("estimated_required_memory_gb", estimated_required_memory_gb)
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative number.")

        usable_memory = (
            available_memory_gb - self.safety_reserve_gb
        )

        if estimated_required_memory_gb > usable_memory:
            return {
                "success": False,
                "reason": "INSUFFICIENT MEMORY FOR EXECUTION",
                "backend": None,
                "estimate_only": True
            }

        cpu_threads = min(
            logical_cores,
            self.max_cpu_threads
        )

        return {
            "success": True,
            "backend": "CPU",
            "cpu_threads": cpu_threads,
            "gpu_offload": False,
            "estimated_required_memory_gb": (
                estimated_required_memory_gb
            ),
            "usable_memory_gb": round(usable_memory, 3),
            "batch_size": 1,
            "status": "CPU EXECUTION PLAN CREATED",
            "estimate_only": True
        }


if __name__ == "__main__":

    scheduler = AdaptiveExecutionScheduler(
        max_cpu_threads=4,
        safety_reserve_gb=0.5
    )

    plan = scheduler.create_execution_plan(
        logical_cores=8,
        available_memory_gb=2.0,
        estimated_required_memory_gb=1.0
    )

    print("\n========== ELASTICMIND ==========")
    print("    ADAPTIVE EXECUTION SCHEDULER")
    print("=================================")

    print("\nEXECUTION PLAN:")
    print(plan)

    print("\nNote: This creates a scheduling plan; it does not execute an LLM.")
