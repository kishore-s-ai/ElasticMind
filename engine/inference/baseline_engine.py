
import re
import shutil
import subprocess
import time
import threading
from pathlib import Path

from engine.inference.runtime_monitor import SystemRuntimeMonitor


class BaselineInferenceEngine:
    """
    CPU-based baseline inference using llama.cpp CLI.

    Measures execution time, generated tokens, tokens/sec,
    and sampled process memory usage.
    """

    def __init__(
        self,
        model_path,
        llama_cli_path=None,
        runtime_monitor_factory=None
    ):
        self.model_path = Path(model_path)

        self.runtime_monitor_factory = (
            runtime_monitor_factory or SystemRuntimeMonitor
        )

        self.llama_cli_path = (
            llama_cli_path or shutil.which("llama-cli")
        )

        if not self.llama_cli_path:
            raise FileNotFoundError(
                "llama-cli executable was not found."
            )

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"GGUF model not found: {self.model_path}"
            )

        if self.model_path.suffix.lower() != ".gguf":
            raise ValueError("Only GGUF models are supported.")

    def _monitor_memory(self, process, samples, stop_event):
        try:
            import psutil

            try:
                monitored = psutil.Process(process.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                return

            while not stop_event.is_set():
                try:
                    memory_mb = (
                        monitored.memory_info().rss / (1024 ** 2)
                    )
                    samples.append(memory_mb)

                except (
                    psutil.NoSuchProcess,
                    psutil.AccessDenied
                ):
                    break

                stop_event.wait(0.1)

        except ImportError:
            pass

    def run(
        self,
        prompt,
        context_size=512,
        max_tokens=64,
        threads=2,
        temperature=None,
        seed=None,
        n_gpu_layers=0
    ):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if not isinstance(context_size, int) or context_size < 128:
            raise ValueError(
                "Context size must be an integer >= 128."
            )

        if not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError(
                "max_tokens must be a positive integer."
            )

        if not isinstance(threads, int) or threads < 1:
            raise ValueError(
                "threads must be a positive integer."
            )

        if not isinstance(n_gpu_layers, int) or n_gpu_layers < 0:
            raise ValueError(
                "n_gpu_layers must be a non-negative integer."
            )

        if temperature is not None and (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or temperature < 0
        ):
            raise ValueError(
                "temperature must be a non-negative number."
            )

        if seed is not None and (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or seed < 0
        ):
            raise ValueError(
                "seed must be a non-negative integer."
            )

        command = [
            str(self.llama_cli_path),
            "--model", str(self.model_path),
            "--prompt", prompt,
            "--ctx-size", str(context_size),
            "--predict", str(max_tokens),
            "--threads", str(threads),
            "--n-gpu-layers", str(n_gpu_layers),
            "--no-display-prompt",
            "--simple-io"
        ]

        if temperature is not None:
            command.extend(["--temp", str(temperature)])

        if seed is not None:
            command.extend(["--seed", str(seed)])

        memory_samples = []
        stop_event = threading.Event()
        runtime_monitor = self.runtime_monitor_factory()
        process = None
        monitor = None
        runtime_summary = None

        start_time = time.perf_counter()
        runtime_monitor.start()

        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace"
            )

            monitor = threading.Thread(
                target=self._monitor_memory,
                args=(process, memory_samples, stop_event),
                daemon=True
            )

            monitor.start()
            stdout, stderr = process.communicate(timeout=300)

        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise TimeoutError(
                "Inference exceeded 300 seconds."
            )

        finally:
            stop_event.set()

            if monitor is not None:
                monitor.join(timeout=2)

            runtime_summary = runtime_monitor.stop()

        elapsed = time.perf_counter() - start_time

        if process.returncode != 0:
            raise RuntimeError(
                f"llama-cli failed:\n{stderr[-3000:]}"
            )

        timings = re.search(
            r"prompt eval time\s*=\s*([\d.]+)\s*ms.*?"
            r"eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens",
            stderr,
            re.IGNORECASE | re.DOTALL
        )

        load_timing = re.search(
            r"load time\s*=\s*([\d.]+)\s*ms",
            stderr,
            re.IGNORECASE
        )

        generation_tokens = None
        tokens_per_second = None
        prompt_eval_ms = None
        generation_ms = None
        model_load_ms = None

        if load_timing:
            model_load_ms = float(load_timing.group(1))

        if timings:
            prompt_eval_ms = float(timings.group(1))
            generation_ms = float(timings.group(2))
            generation_tokens = int(timings.group(3))

            if generation_ms > 0:
                tokens_per_second = (
                    generation_tokens * 1000 / generation_ms
                )

        return {
            "success": True,
            "backend": "CPU",
            "output": stdout.strip(),
            "elapsed_seconds": round(elapsed, 3),
            "model_load_ms": model_load_ms,
            "model_load_measurement": (
                "Parsed from llama.cpp timing output when reported."
            ),
            "prompt_eval_ms": prompt_eval_ms,
            "generation_ms": generation_ms,
            "generated_tokens": generation_tokens,
            "tokens_per_second": (
                round(tokens_per_second, 2)
                if tokens_per_second is not None else None
            ),
            "peak_sampled_process_ram_mb": (
                round(max(memory_samples), 2)
                if memory_samples else None
            ),
            "memory_measurement": (
                "100ms process RSS sampling; "
                "not guaranteed to capture absolute peak"
            ),
            "runtime": runtime_summary,
            "generation_settings": {
                "temperature": temperature,
                "seed": seed
            },
            "runtime_settings": {
                "threads": threads,
                "n_gpu_layers": n_gpu_layers
            },
            "return_code": process.returncode,
            "stderr": stderr[-2000:]
        }
