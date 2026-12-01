
import re
import shutil
import subprocess
import time
import threading
from pathlib import Path

from engine.evaluation.execution_labels import MEASURED
from engine.experiments.provenance import ExperimentProvenanceBuilder
from engine.inference.runtime_monitor import SystemRuntimeMonitor


class BaselineInferenceEngine:
    """
    CPU-based baseline inference using llama.cpp CLI.

    Measures execution time, generated tokens, tokens/sec,
    and sampled process memory usage.
    """

    @staticmethod
    def _read_llama_cpp_version(llama_cli_path):
        try:
            version_process = subprocess.run(
                [str(llama_cli_path), "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            return None

        output = "\n".join([
            version_process.stdout or "",
            version_process.stderr or ""
        ]).strip()
        return output or None

    def __init__(
        self,
        model_path,
        llama_cli_path=None,
        runtime_monitor_factory=None,
        llama_cpp_version=None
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

        self.provenance_builder = ExperimentProvenanceBuilder()
        self.model_filename = self.model_path.name

        try:
            self.model_size_bytes = self.model_path.stat().st_size
        except OSError:
            self.model_size_bytes = None

        self.model_sha256 = self.provenance_builder.compute_model_hash(
            self.model_path
        )
        self.llama_cpp_version = (
            llama_cpp_version
            or self._read_llama_cpp_version(self.llama_cli_path)
        )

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
            "--simple-io",
            "--single-turn",
            "--show-timings",
            "--perf",
            "--verbose"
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
        monitor_started = False

        try:
            runtime_monitor.start()
            monitor_started = True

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

            if monitor_started:
                runtime_summary = runtime_monitor.stop()

        elapsed = time.perf_counter() - start_time
        combined_output = f"{stdout or ''}\n{stderr or ''}"

        number_pattern = r"(\d+(?:\.\d+)?)"
        throughput_pattern = (
            r"(?:\s*\(\s*" + number_pattern + r"\s*"
            r"(?:tokens?\s*(?:per\s+second|/\s*s)|t\s*/\s*s)\b[^)]*\))?"
        )

        load_timing = re.search(
            r"load\s+time\s*=\s*" + number_pattern + r"\s*ms",
            combined_output,
            re.IGNORECASE
        )

        prompt_timing = re.search(
            r"prompt\s+eval\s+time\s*=\s*" + number_pattern + r"\s*ms"
            r"(?:\s*/\s*(\d+)\s*tokens)?" + throughput_pattern,
            combined_output,
            re.IGNORECASE
        )

        generation_timing = None
        generation_pattern = re.compile(
            r"eval\s+time\s*=\s*" + number_pattern + r"\s*ms"
            r"(?:\s*/\s*(\d+)\s*tokens)?" + throughput_pattern,
            re.IGNORECASE
        )
        for match in generation_pattern.finditer(combined_output):
            line_start = combined_output.rfind("\n", 0, match.start()) + 1
            line_end = combined_output.find("\n", match.start())
            if line_end < 0:
                line_end = len(combined_output)
            line = combined_output[line_start:line_end]
            if re.search(r"prompt\s+eval\s+time", line, re.IGNORECASE):
                continue
            generation_timing = match
            break

        if process.returncode != 0:
            raise RuntimeError(
                f"llama-cli failed:\n{stderr[-3000:]}"
            )

        def parse_number(value):
            return float(value) if value is not None else None

        def parse_count(value):
            return int(value) if value is not None else None

        model_load_ms = (
            parse_number(load_timing.group(1)) if load_timing else None
        )

        prompt_eval_ms = None
        prompt_tokens = None
        prompt_tokens_per_second = None
        if prompt_timing:
            prompt_eval_ms = parse_number(prompt_timing.group(1))
            prompt_tokens = parse_count(prompt_timing.group(2))
            prompt_tokens_per_second = parse_number(prompt_timing.group(3))
            if (
                prompt_tokens_per_second is None
                and prompt_tokens is not None
                and prompt_eval_ms is not None
                and prompt_eval_ms > 0
            ):
                prompt_tokens_per_second = (
                    prompt_tokens * 1000 / prompt_eval_ms
                )

        generation_ms = None
        generation_tokens = None
        generation_tokens_per_second = None
        tokens_per_second_measurement = None
        if generation_timing:
            generation_ms = parse_number(generation_timing.group(1))
            generation_tokens = parse_count(generation_timing.group(2))
            generation_tokens_per_second = parse_number(
                generation_timing.group(3)
            )
            tokens_per_second_measurement = (
                "REPORTED_BY_LLAMA_CPP"
                if generation_tokens_per_second is not None
                else None
            )
            if (
                generation_tokens_per_second is None
                and generation_tokens is not None
                and generation_ms is not None
                and generation_ms > 0
            ):
                generation_tokens_per_second = (
                    generation_tokens * 1000 / generation_ms
                )
                tokens_per_second_measurement = (
                    "DERIVED_FROM_LLAMA_CPP_TIMING"
                )

        tokens_per_second = generation_tokens_per_second

        return {
            "success": True,
            "measurement_status": MEASURED,
            "backend": "CPU",
            "output": (stdout or "").strip(),
            "elapsed_seconds": round(elapsed, 3),
            "model_path": str(self.model_path),
            "model_filename": getattr(
                self,
                "model_filename",
                self.model_path.name
            ),
            "model_size_bytes": getattr(
                self,
                "model_size_bytes",
                None
            ),
            "model_sha256": getattr(self, "model_sha256", None),
            "llama_cpp_version": getattr(
                self,
                "llama_cpp_version",
                None
            ),
            "model_load_ms": model_load_ms,
            "model_load_measurement": (
                "Parsed from llama.cpp timing output when reported."
            ),
            "prompt_eval_ms": prompt_eval_ms,
            "prompt_tokens": prompt_tokens,
            "prompt_tokens_per_second": (
                round(prompt_tokens_per_second, 2)
                if prompt_tokens_per_second is not None else None
            ),
            "generation_ms": generation_ms,
            "generation_tokens": generation_tokens,
            "generated_tokens": generation_tokens,
            "generation_tokens_per_second": (
                round(generation_tokens_per_second, 2)
                if generation_tokens_per_second is not None else None
            ),
            "tokens_per_second": (
                round(tokens_per_second, 2)
                if tokens_per_second is not None else None
            ),
            "tokens_per_second_measurement": tokens_per_second_measurement,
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
            "reproducibility": {
                "prompt": prompt,
                "generation_settings": {
                    "context_size": context_size,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "seed": seed
                },
                "runtime_settings": {
                    "threads": threads,
                    "n_gpu_layers": n_gpu_layers,
                    "llama_cli_path": str(self.llama_cli_path),
                    "llama_cpp_version": getattr(
                        self,
                        "llama_cpp_version",
                        None
                    )
                },
                "model_filename": getattr(
                    self,
                    "model_filename",
                    self.model_path.name
                ),
                "model_path": str(self.model_path),
                "model_size_bytes": getattr(
                    self,
                    "model_size_bytes",
                    None
                ),
                "model_sha256": getattr(self, "model_sha256", None),
                "llama_cpp_version": getattr(
                    self,
                    "llama_cpp_version",
                    None
                )
            },
            "return_code": process.returncode,
            "stderr": (stderr or "")[-2000:]
        }
