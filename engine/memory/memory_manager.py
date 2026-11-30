
import math
import psutil


class DynamicMemoryManager:

    def __init__(self, safety_reserve_gb=0.5):
        if (
            not isinstance(safety_reserve_gb, (int, float))
            or not math.isfinite(safety_reserve_gb)
            or safety_reserve_gb < 0
        ):
            raise ValueError("Safety reserve must be a non-negative number.")

        self.safety_reserve_gb = float(safety_reserve_gb)

        # Logical commitments tracked by ElasticMind.
        # These do not physically reserve operating-system RAM.
        self.allocations = {}

    def get_memory_snapshot(self):

        memory = psutil.virtual_memory()

        available_gb = memory.available / (1024 ** 3)

        usable_budget_gb = max(
            0.0,
            available_gb - self.safety_reserve_gb
        )

        committed_gb = sum(self.allocations.values())

        remaining_gb = max(
            0.0,
            usable_budget_gb - committed_gb
        )

        return {
            "total_ram_gb": round(memory.total / (1024 ** 3), 2),
            "available_ram_gb": round(available_gb, 3),
            "safety_reserve_gb": self.safety_reserve_gb,
            "usable_budget_gb": round(usable_budget_gb, 3),
            "committed_memory_gb": round(committed_gb, 3),
            "remaining_budget_gb": round(remaining_gb, 3),
            "overcommitted": committed_gb > usable_budget_gb
        }

    def allocate(self, task_name, memory_gb):

        if not isinstance(task_name, str) or not task_name.strip():
            raise ValueError("Task name must be a non-empty string.")

        if (
            not isinstance(memory_gb, (int, float))
            or not math.isfinite(memory_gb)
            or memory_gb <= 0
        ):
            raise ValueError("Memory request must be a positive number.")

        task_name = task_name.strip()

        if task_name in self.allocations:
            return {
                "success": False,
                "reason": "Task already has a memory allocation."
            }

        snapshot = self.get_memory_snapshot()

        if snapshot["overcommitted"]:
            return {
                "success": False,
                "reason": "Existing commitments exceed the current memory budget."
            }

        if memory_gb > snapshot["remaining_budget_gb"]:
            return {
                "success": False,
                "reason": "Insufficient memory budget for this allocation."
            }

        self.allocations[task_name] = float(memory_gb)

        return {
            "success": True,
            "task": task_name,
            "allocated_gb": round(memory_gb, 3),
            "remaining_budget_gb": self.get_memory_snapshot()[
                "remaining_budget_gb"
            ]
        }

    def release(self, task_name):

        if task_name not in self.allocations:
            return {
                "success": False,
                "reason": "No allocation found for this task."
            }

        released_gb = self.allocations.pop(task_name)

        return {
            "success": True,
            "task": task_name,
            "released_gb": round(released_gb, 3)
        }

    def get_status(self):

        snapshot = self.get_memory_snapshot()

        return {
            **snapshot,
            "active_tasks": len(self.allocations),
            "allocations": {
                name: round(amount, 3)
                for name, amount in self.allocations.items()
            }
        }

    def display_report(self):

        print("\n========== ELASTICMIND ==========")
        print("       DYNAMIC MEMORY MANAGER")
        print("=================================")

        print("\nINITIAL MEMORY STATUS:")
        print(self.get_status())

        print("\nTEST ALLOCATION:")

        result = self.allocate(
            task_name="demo_inference_task",
            memory_gb=0.05
        )

        print(result)

        print("\nMEMORY STATUS AFTER ALLOCATION:")
        print(self.get_status())

        print("\nRELEASING TEST ALLOCATION:")

        release_result = self.release("demo_inference_task")
        print(release_result)

        print("\nFINAL MEMORY STATUS:")
        print(self.get_status())

        print(
            "\nNote: Allocations are logical commitments, "
            "not physical RAM reservations."
        )


if __name__ == "__main__":

    manager = DynamicMemoryManager(safety_reserve_gb=0.5)
    manager.display_report()
