
import platform
import os
import psutil
import json


class HardwareAnalyzer:

    def get_cpu_info(self):
        return {
            "processor": platform.processor(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "architecture": platform.machine()
        }

    def get_memory_info(self):
        memory = psutil.virtual_memory()

        return {
            "total_gb": round(memory.total / (1024 ** 3), 2),
            "available_gb": round(memory.available / (1024 ** 3), 2),
            "used_percent": memory.percent
        }

    def get_gpu_info(self):
        # Initial Windows GPU discovery.
        # Dedicated GPU memory is not assumed to equal shared memory.
        if platform.system() == "Windows":
            import subprocess

            try:
                result = subprocess.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-Command",
                        "Get-CimInstance Win32_VideoController | "
                        "Select-Object Name, AdapterRAM | "
                        "ConvertTo-Json -Compress"
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10
                )

                if result.returncode == 0 and result.stdout.strip():
                    data = json.loads(result.stdout)
                    if isinstance(data, dict):
                        data = [data]

                    return [
                        {
                            "name": item.get("Name"),
                            "adapter_ram_bytes": item.get("AdapterRAM")
                        }
                        for item in data
                    ]

            except (subprocess.SubprocessError, json.JSONDecodeError):
                pass

        return []

    def get_system_info(self):
        disk = psutil.disk_usage(os.path.abspath(os.sep))

        return {
            "operating_system": platform.system(),
            "os_version": platform.version(),
            "cpu": self.get_cpu_info(),
            "memory": self.get_memory_info(),
            "gpu": self.get_gpu_info(),
            "disk": {
                "total_gb": round(disk.total / (1024 ** 3), 2),
                "free_gb": round(disk.free / (1024 ** 3), 2)
            }
        }

    def display_report(self):
        report = self.get_system_info()

        print("\n========== ELASTICMIND ==========")
        print("       HARDWARE ANALYZER")
        print("=================================")

        print(json.dumps(report, indent=4))

        print("\nHardware profiling completed.")


if __name__ == "__main__":
    analyzer = HardwareAnalyzer()
    analyzer.display_report()
