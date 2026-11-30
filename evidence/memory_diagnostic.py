import json
import os
from pathlib import Path

import psutil


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GB_BYTES = 1024 ** 3
MB_BYTES = 1024 ** 2


class MemoryDiagnostic:
    def __init__(
        self,
        disk_path=None,
        top_process_count=10,
        cpu_interval_seconds=1.0
    ):
        if (
            isinstance(top_process_count, bool)
            or not isinstance(top_process_count, int)
            or top_process_count < 1
        ):
            raise ValueError("top_process_count must be a positive integer.")

        if (
            isinstance(cpu_interval_seconds, bool)
            or not isinstance(cpu_interval_seconds, (int, float))
            or cpu_interval_seconds <= 0
        ):
            raise ValueError("cpu_interval_seconds must be positive.")

        self.disk_path = Path(disk_path) if disk_path else PROJECT_ROOT
        self.top_process_count = top_process_count
        self.cpu_interval_seconds = float(cpu_interval_seconds)

    def get_memory_snapshot(self):
        memory = psutil.virtual_memory()

        return {
            "total_ram_gb": round(memory.total / GB_BYTES, 3),
            "available_ram_gb": round(memory.available / GB_BYTES, 3),
            "used_ram_percent": memory.percent,
            "measurement_type": "real_system_snapshot"
        }

    def get_cpu_snapshot(self):
        return {
            "cpu_usage_percent": psutil.cpu_percent(
                interval=self.cpu_interval_seconds
            ),
            "sample_interval_seconds": self.cpu_interval_seconds,
            "measurement_type": "real_system_snapshot"
        }

    def get_top_memory_processes(self):
        processes = []
        skipped_process_count = 0

        for process in psutil.process_iter(["name"]):
            try:
                name = process.info.get("name") or "UNKNOWN"
                memory_bytes = process.memory_info().rss
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                skipped_process_count += 1
                continue

            processes.append({
                "process_name": name,
                "memory_mb": round(memory_bytes / MB_BYTES, 1),
                "memory_gb": round(memory_bytes / GB_BYTES, 3)
            })

        processes.sort(key=lambda item: item["memory_gb"], reverse=True)

        return {
            "top_processes": processes[:self.top_process_count],
            "listed_process_count": len(processes[:self.top_process_count]),
            "skipped_process_count": skipped_process_count,
            "details_excluded": [
                "pid",
                "command_line",
                "process_id",
                "parent_process"
            ],
            "measurement_type": "real_system_snapshot"
        }

    def get_disk_snapshot(self):
        target = str(self.disk_path)
        if not os.path.exists(target):
            target = os.path.abspath(os.sep)

        disk = psutil.disk_usage(target)

        return {
            "path": target,
            "total_disk_gb": round(disk.total / GB_BYTES, 3),
            "free_disk_gb": round(disk.free / GB_BYTES, 3),
            "used_disk_percent": disk.percent,
            "measurement_type": "real_system_snapshot"
        }

    def collect(self):
        return {
            "diagnostic": "ELASTICMIND_READ_ONLY_MEMORY_DIAGNOSTIC",
            "read_only": True,
            "automatic_process_actions": "NONE",
            "memory": self.get_memory_snapshot(),
            "cpu": self.get_cpu_snapshot(),
            "top_memory_consumers": self.get_top_memory_processes(),
            "disk": self.get_disk_snapshot(),
            "manual_recommendations": [
                "Save your work and close unused applications manually.",
                "Close unused browser tabs and background apps you recognize.",
                "Restart Windows if memory remains low after closing apps.",
                "Do not terminate processes automatically from this tool.",
                "Rerun preflight only after available RAM is at least 2.0 GB."
            ]
        }


if __name__ == "__main__":
    diagnostic = MemoryDiagnostic(top_process_count=10)
    print(json.dumps(diagnostic.collect(), indent=2, ensure_ascii=False))
