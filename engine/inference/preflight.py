import math
import os
from pathlib import Path

import psutil


GB_BYTES = 1024 ** 3


class InferencePreflight:
    def __init__(
        self,
        required_available_ram_gb=2.0,
        safety_reserve_gb=0.5,
        minimum_free_disk_gb=1.0,
        root_path=None
    ):
        self.required_available_ram_gb = self._validate_number(
            required_available_ram_gb,
            "required_available_ram_gb",
            minimum=0.1,
            allow_zero=False
        )
        self.safety_reserve_gb = self._validate_number(
            safety_reserve_gb,
            "safety_reserve_gb",
            minimum=0,
            allow_zero=True
        )
        self.minimum_free_disk_gb = self._validate_number(
            minimum_free_disk_gb,
            "minimum_free_disk_gb",
            minimum=0,
            allow_zero=True
        )
        self.root_path = Path(root_path) if root_path else Path(
            __file__
        ).resolve().parents[2]

    @staticmethod
    def _validate_number(
        value,
        name,
        minimum,
        allow_zero
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number.")

        value = float(value)

        if allow_zero:
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}.")
        elif value <= minimum:
            raise ValueError(f"{name} must be greater than {minimum}.")

        return value

    def get_memory_snapshot(self):
        memory = psutil.virtual_memory()
        available_gb = memory.available / GB_BYTES

        return {
            "total_ram_gb": round(memory.total / GB_BYTES, 3),
            "available_ram_gb": round(available_gb, 3),
            "used_percent": memory.percent,
            "required_available_ram_gb": self.required_available_ram_gb,
            "safety_reserve_gb": self.safety_reserve_gb,
            "usable_after_reserve_gb": round(
                max(0.0, available_gb - self.safety_reserve_gb),
                3
            ),
            "meets_ram_target": (
                available_gb >= self.required_available_ram_gb
            ),
            "measurement_type": "real_system_snapshot"
        }

    def get_disk_snapshot(self):
        target = str(self.root_path)
        if not os.path.exists(target):
            target = os.path.abspath(os.sep)

        disk = psutil.disk_usage(target)
        free_gb = disk.free / GB_BYTES

        return {
            "path": target,
            "total_gb": round(disk.total / GB_BYTES, 3),
            "free_gb": round(free_gb, 3),
            "minimum_free_disk_gb": self.minimum_free_disk_gb,
            "measurement_type": "real_system_snapshot"
        }

    def inspect_model_file(self, model_path):
        path = Path(model_path)
        result = {
            "path": str(path),
            "exists": path.is_file(),
            "suffix": path.suffix.lower(),
            "size_gb": None
        }

        if path.is_file():
            result["size_gb"] = round(
                path.stat().st_size / GB_BYTES,
                6
            )

        return result

    def check(self, model_path=None, expected_download_gb=0.0):
        expected_download_gb = self._validate_number(
            expected_download_gb,
            "expected_download_gb",
            minimum=0,
            allow_zero=True
        )

        memory = self.get_memory_snapshot()
        disk = self.get_disk_snapshot()
        reasons = []

        if not memory["meets_ram_target"]:
            reasons.append(
                "Available RAM is below the "
                f"{self.required_available_ram_gb} GB target."
            )

        if memory["usable_after_reserve_gb"] <= 0:
            reasons.append(
                "No usable RAM remains after the safety reserve."
            )

        required_disk_gb = (
            self.minimum_free_disk_gb + expected_download_gb
        )

        disk_ok = disk["free_gb"] >= required_disk_gb

        if not disk_ok:
            reasons.append(
                "Free disk space is below the required "
                f"{round(required_disk_gb, 3)} GB."
            )

        model_check = None
        if model_path is not None:
            model_check = self.inspect_model_file(model_path)

            if not model_check["exists"]:
                reasons.append("Model file was not found.")

            if model_check["suffix"] != ".gguf":
                reasons.append("Model file is not a .gguf file.")

        allowed = not reasons

        if expected_download_gb > 0:
            action = (
                "ALLOW_MODEL_DOWNLOAD"
                if allowed
                else "BLOCK_MODEL_DOWNLOAD"
            )
        else:
            action = "ALLOW_INFERENCE" if allowed else "BLOCK_INFERENCE"

        return {
            "status": "READY" if allowed else "BLOCKED",
            "allowed": allowed,
            "action": action,
            "reasons": reasons,
            "memory": memory,
            "disk": disk,
            "model_file": model_check,
            "expected_download_gb": expected_download_gb,
            "estimate_only": False,
            "guarantee": (
                "Safety gate only. Passing this check does not guarantee "
                "that model loading or inference will succeed."
            )
        }


if __name__ == "__main__":
    import json

    preflight = InferencePreflight()
    print(json.dumps(preflight.check(), indent=4))
