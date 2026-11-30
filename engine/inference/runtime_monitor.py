import threading

import psutil


class RuntimeMonitor:
    def start(self):
        return None

    def stop(self):
        return {
            "measurement_type": "runtime_monitor_interface",
            "sample_count": 0
        }


class NullRuntimeMonitor(RuntimeMonitor):
    def __init__(self):
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True
        return None

    def stop(self):
        self.stopped = True
        return {
            "measurement_type": "null_runtime_monitor",
            "sample_count": 0,
            "cpu_usage_percent_average": None,
            "cpu_usage_percent_peak": None,
            "available_ram_gb_minimum": None,
            "used_ram_gb_maximum": None,
            "used_ram_percent_maximum": None
        }


class SystemRuntimeMonitor(RuntimeMonitor):
    def __init__(self, interval_seconds=0.1):
        if (
            isinstance(interval_seconds, bool)
            or not isinstance(interval_seconds, (int, float))
            or interval_seconds <= 0
        ):
            raise ValueError("interval_seconds must be positive.")

        self.interval_seconds = float(interval_seconds)
        self.samples = []
        self._stop_event = None
        self._thread = None

    def start(self):
        psutil.cpu_percent(interval=None)
        self.samples = []
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._sample_loop,
            daemon=True
        )
        self._thread.start()
        return None

    def _sample_loop(self):
        while not self._stop_event.wait(self.interval_seconds):
            self.capture_sample()

    def capture_sample(self):
        memory = psutil.virtual_memory()
        available_gb = memory.available / (1024 ** 3)
        used_gb = memory.used / (1024 ** 3)

        sample = {
            "cpu_usage_percent": psutil.cpu_percent(interval=None),
            "available_ram_gb": round(available_gb, 3),
            "used_ram_gb": round(used_gb, 3),
            "used_ram_percent": memory.percent
        }

        self.samples.append(sample)
        return sample

    def stop(self):
        if self._stop_event is not None:
            self._stop_event.set()

        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

        return self.summary()

    def summary(self):
        samples = list(self.samples)
        sample_count = len(samples)

        def values(name):
            return [
                item[name]
                for item in samples
                if item.get(name) is not None
            ]

        cpu_values = values("cpu_usage_percent")
        available_values = values("available_ram_gb")
        used_gb_values = values("used_ram_gb")
        used_percent_values = values("used_ram_percent")

        return {
            "measurement_type": "real_system_runtime_sampling",
            "sample_count": sample_count,
            "sample_interval_seconds": self.interval_seconds,
            "cpu_usage_percent_average": (
                round(sum(cpu_values) / len(cpu_values), 2)
                if cpu_values else None
            ),
            "cpu_usage_percent_peak": (
                round(max(cpu_values), 2)
                if cpu_values else None
            ),
            "available_ram_gb_minimum": (
                round(min(available_values), 3)
                if available_values else None
            ),
            "used_ram_gb_maximum": (
                round(max(used_gb_values), 3)
                if used_gb_values else None
            ),
            "used_ram_percent_maximum": (
                round(max(used_percent_values), 2)
                if used_percent_values else None
            )
        }
