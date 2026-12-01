from engine.inference.baseline_engine import BaselineInferenceEngine
from engine.evaluation.execution_labels import (
    LOCAL_CPU_EXECUTION,
    CLOUD_EXECUTION,
    MEASURED,
    PREPARED_NOT_EXECUTED,
    validate_execution_labels
)
import subprocess
import shutil
import os


class RealInferenceExecutor:
    """
    Minimal real executor adapter that runs genuine llama.cpp inference
    through the BaselineInferenceEngine and returns measured results
    with correct execution labels.

    The execution_class is configurable:
      - CLOUD_EXECUTION for Kaggle CPU notebook execution
      - LOCAL_CPU_EXECUTION for actual local laptop execution

    This is NOT a mock runner. It executes real inference and labels
    the results with the configured execution class and MEASURED status.
    """

    def __init__(self, model_path, llama_cli_path=None, threads=2,
                 context_size=512, max_tokens=64, temperature=0.0, seed=42,
                 execution_class=CLOUD_EXECUTION):
        self.model_path = model_path
        self.threads = threads
        self.context_size = context_size
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.seed = seed
        self.execution_class = execution_class

        # Robust llama-cli discovery
        self.llama_cli_path = (
            llama_cli_path
            or self._find_llama_cli()
            or self._fallback_llama_cli()
        )

        if not self.llama_cli_path:
            raise FileNotFoundError(
                "llama-cli executable was not found. "
                "Install llama.cpp or specify llama_cli_path explicitly."
            )

    def _find_llama_cli(self):
        """Try shutil.which first."""
        path = shutil.which("llama-cli")
        if path:
            return path
        return None

    def _fallback_llama_cli(self):
        """Try common install locations."""
        candidates = [
            os.path.join(
                os.environ.get(
                    "PROGRAMFILES",
                    "C:\\Program Files"
                ),
                "LLama.cpp\\bin\\llama-cli.exe"
            ),
            os.path.join(
                os.environ.get(
                    "ProgramFiles(x86)",
                    "C:\\Program Files (x86)"
                ),
                "LLama.cpp\\bin\\llama-cli.exe"
            ),
            os.path.join(
                os.getenv("HOME") or "",
                ".local", "bin", "llama-cli"
            ),
        ]
        for c in candidates:
            if os.path.isfile(c) and os.access(c, os.X_OK):
                return c
        return None

    def _build_prompt_dataset(self):
        """Define the 3 workload categories with proper prompts."""
        return {
            "short": "What is the capital of France?",
            "medium": "Artificial intelligence is transforming industries by",
            "long": "In recent years, the field of machine learning has seen remarkable"
                   " advancements. Neural networks, particularly transformer-based"
                   " architectures, have demonstrated unprecedented capabilities in"
                   " natural language processing, computer vision, and beyond."
                   " These models have become increasingly large and capable,"
                   " driving innovation across numerous sectors including healthcare,"
                   " finance, transportation, and creative industries."
        }

    def run_benchmark(self, workload_name=None):
        """
        Run genuine llama.cpp inference and return measured results.

        Returns a dict with:
        - execution_class: configurable (CLOUD_EXECUTION or LOCAL_CPU_EXECUTION)
        - measurement_status: MEASURED (only after successful real inference)
        - success: True
        - All inference metrics from BaselineInferenceEngine
        """
        prompts = self._build_prompt_dataset()

        if workload_name and workload_name in prompts:
            prompt = prompts[workload_name]
        else:
            prompt = prompts.get("short", "What is the capital of France?")

        # Run baseline inference through llama.cpp
        engine = BaselineInferenceEngine(
            model_path=self.model_path,
            llama_cli_path=self.llama_cli_path,
        )

        result = engine.run(
            prompt=prompt,
            context_size=self.context_size,
            max_tokens=self.max_tokens,
            threads=self.threads,
            temperature=self.temperature,
            seed=self.seed,
        )

        # Set measurement_status to MEASURED only after successful real inference
        if result.get("success") is True:
            result["measurement_status"] = MEASURED
        else:
            result["measurement_status"] = "FAILED"

        # Use the configured execution class (not hardcoded)
        result["execution_class"] = self.execution_class
        result["evidence_class"] = self.execution_class

        # Set claim_label based on execution class and measurement status
        from engine.evaluation.execution_labels import claim_label_for_status
        result["claim_label"] = claim_label_for_status(
            result["measurement_status"],
            self.execution_class
        )

        # Validate execution labels are consistent
        validation_errors = validate_execution_labels(result)
        if validation_errors:
            result["_validation_warnings"] = validation_errors
        else:
            result["_validation_warnings"] = []

        # Add provenance information
        result["_workload"] = workload_name or "default"
        result["_execution_path"] = "baseline_engine.run()"
        result["_execution_class_configurable"] = self.execution_class

        return result

    def run_all_workloads(self):
        """Run all three workload categories and return results."""
        prompts = self._build_prompt_dataset()
        results = {}

        for workload_name in ["short", "medium", "long"]:
            result = self.run_benchmark(workload_name=workload_name)
            results[workload_name] = result

        return results