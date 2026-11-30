import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

LOG_PATH = (
    PROJECT_ROOT
    / "evidence"
    / "logs"
    / (
        "demos_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        + ".log"
    )
)

import psutil

from engine.evaluation.quality_budget import QualityBudgetController
from engine.evaluation.response_evaluator import QualityEvaluator
from engine.hardware.analyzer import HardwareAnalyzer
from engine.inference.benchmark_runner import BenchmarkRunner
from engine.inference.preflight import InferencePreflight
from engine.memory.memory_manager import DynamicMemoryManager
from engine.models.model_analyzer import ModelAnalyzer
from engine.models.model_catalog import ModelCatalog
from engine.optimizer.configuration_optimizer import (
    AdaptiveConfigurationOptimizer
)
from engine.optimizer.feasibility import ResourceFeasibilityEngine
from engine.scheduler.execution_scheduler import (
    AdaptiveExecutionScheduler
)
from engine.scheduler.inference_controller import (
    AdaptiveInferenceController
)


def emit(title, payload):
    block = (
        "\n===== " + title + " =====\n"
        + json.dumps(payload, indent=2, ensure_ascii=False)
    )
    print(block)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(block + "\n")


class FakeFeasibilityEngine:
    def evaluate(
        self,
        model_size_gb,
        kv_cache_gb=0.5,
        runtime_overhead_gb=0.5
    ):
        required = (
            model_size_gb * 1.2
            + kv_cache_gb
            + runtime_overhead_gb
        )

        return {
            "estimated_required_memory_gb": round(required, 3),
            "available_memory_budget_gb": 1.0,
            "status": (
                "FEASIBLE" if required <= 1.0 else "NOT FEASIBLE"
            ),
            "estimate_only": True,
            "source": "audit_stub_not_real_system_memory"
        }


def main():
    emit("AUDIT_LOG_PATH", str(LOG_PATH))

    emit("ENVIRONMENT", {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "psutil_version": psutil.__version__
    })

    llama_path = shutil.which("llama-cli")
    llama_info = {
        "llama_cli_path": llama_path,
        "version_return_code": None,
        "version_stdout": "",
        "version_stderr": "",
        "help_return_code": None,
        "verified_flags": {}
    }

    if llama_path:
        try:
            version = subprocess.run(
                [llama_path, "--version"],
                capture_output=True,
                text=True,
                timeout=20
            )
            llama_info["version_return_code"] = version.returncode
            llama_info["version_stdout"] = version.stdout.strip()
            llama_info["version_stderr"] = version.stderr.strip()
        except Exception as error:
            llama_info["version_error"] = str(error)

        try:
            help_result = subprocess.run(
                [llama_path, "--help"],
                capture_output=True,
                text=True,
                timeout=20
            )
            llama_info["help_return_code"] = help_result.returncode
            help_text = help_result.stdout + help_result.stderr

            flags = [
                "--model",
                "--prompt",
                "--ctx-size",
                "--predict",
                "--threads",
                "--n-gpu-layers",
                "--no-display-prompt",
                "--simple-io"
            ]

            for flag in flags:
                llama_info["verified_flags"][flag] = flag in help_text
        except Exception as error:
            llama_info["help_error"] = str(error)

    emit("LLAMA_CLI_INSPECTION", llama_info)

    emit("HARDWARE_ANALYZER", HardwareAnalyzer().get_system_info())

    models = ModelAnalyzer().scan_models()
    emit("MODEL_ANALYZER", {
        "model_directory": str(PROJECT_ROOT / "models"),
        "detected_models": models,
        "detected_model_count": len(models)
    })

    feasibility = ResourceFeasibilityEngine()

    emit("FEASIBILITY_ENGINE", {
        "memory_budget": feasibility.get_memory_budget(),
        "small_configuration": feasibility.evaluate(
            model_size_gb=0.005,
            kv_cache_gb=0.005,
            runtime_overhead_gb=0.005
        ),
        "large_configuration": feasibility.evaluate(
            model_size_gb=5.0,
            kv_cache_gb=0.2,
            runtime_overhead_gb=0.2
        )
    })

    configurations = [
        {
            "name": "tiny",
            "model_size_gb": 0.005,
            "kv_cache_gb": 0.005,
            "runtime_overhead_gb": 0.005,
            "quality_retention_estimate": 80
        },
        {
            "name": "small",
            "model_size_gb": 0.01,
            "kv_cache_gb": 0.01,
            "runtime_overhead_gb": 0.01,
            "quality_retention_estimate": 95
        },
        {
            "name": "large",
            "model_size_gb": 5.0,
            "kv_cache_gb": 0.2,
            "runtime_overhead_gb": 0.2,
            "quality_retention_estimate": 99
        }
    ]

    optimizer = AdaptiveConfigurationOptimizer()
    emit("CONFIGURATION_OPTIMIZER", {
        "inputs": configurations,
        "inputs_are_hypothetical": True,
        "result": optimizer.optimize(configurations)
    })

    quality_controller = QualityBudgetController()
    quality_controller.optimizer.feasibility_engine = (
        FakeFeasibilityEngine()
    )

    emit("QUALITY_BUDGET_THRESHOLD_90", {
        "inputs_are_hypothetical": True,
        "memory_feasibility_source": "audit_stub",
        "result": quality_controller.select(
            configurations,
            minimum_quality_retention=90
        )
    })

    emit("QUALITY_BUDGET_THRESHOLD_99", {
        "inputs_are_hypothetical": True,
        "memory_feasibility_source": "audit_stub",
        "result": quality_controller.select(
            configurations,
            minimum_quality_retention=99
        )
    })

    memory_manager = DynamicMemoryManager(safety_reserve_gb=0.5)
    allocation = memory_manager.allocate("audit_task", 0.01)
    rejection = memory_manager.allocate("too_large_task", 99.0)
    status_before_release = memory_manager.get_status()
    release = memory_manager.release("audit_task")

    emit("DYNAMIC_MEMORY_MANAGER", {
        "initial_snapshot": memory_manager.get_memory_snapshot(),
        "allocation": allocation,
        "insufficient_allocation": rejection,
        "status_before_release": status_before_release,
        "release": release,
        "logical_allocation_warning": (
            "ElasticMind allocations are logical commitments only, "
            "not physical OS RAM reservations."
        )
    })

    controller_configurations = [
        {
            "name": "controller_tiny",
            "model_size_gb": 0.005,
            "kv_cache_gb": 0.005,
            "runtime_overhead_gb": 0.005,
            "quality_retention_estimate": 92
        },
        {
            "name": "controller_small",
            "model_size_gb": 0.01,
            "kv_cache_gb": 0.01,
            "runtime_overhead_gb": 0.01,
            "quality_retention_estimate": 95
        }
    ]

    controller = AdaptiveInferenceController()
    controller_result = controller.start_inference(
        task_id="audit_controller_task",
        configurations=controller_configurations,
        minimum_quality_retention=90
    )

    finish_result = controller.finish_inference(
        "audit_controller_task"
    )

    emit("INFERENCE_CONTROLLER_INTEGRATION", {
        "inputs_are_hypothetical": True,
        "start_result": controller_result,
        "finish_result": finish_result,
        "llm_execution_performed": False
    })

    scheduler = AdaptiveExecutionScheduler(
        max_cpu_threads=4,
        safety_reserve_gb=0.5
    )

    emit("EXECUTION_SCHEDULER", {
        "cpu_limited_plan": scheduler.create_execution_plan(
            logical_cores=8,
            available_memory_gb=2.0,
            estimated_required_memory_gb=0.5
        ),
        "insufficient_memory_plan": scheduler.create_execution_plan(
            logical_cores=8,
            available_memory_gb=0.6,
            estimated_required_memory_gb=5.0
        ),
        "small_memory_plan": scheduler.create_execution_plan(
            logical_cores=8,
            available_memory_gb=0.69,
            estimated_required_memory_gb=0.02
        )
    })

    preflight = InferencePreflight()
    emit("PREFLIGHT_RUNTIME_GATE", preflight.check())

    catalog = ModelCatalog()
    emit("MODEL_CATALOG_DOWNLOAD_GATE", {
        "recommended_download": catalog.recommended_download(),
        "preflight": catalog.preflight_recommended_download()
    })

    dataset_path = (
        PROJECT_ROOT / "experiments" / "evaluation_set_v1.jsonl"
    )
    samples = QualityEvaluator.load_dataset(dataset_path)

    simulated_baseline = {
        "capital_france": "Paris",
        "number_four": "4",
        "memory_sentence": "Memory is important.",
        "avoid_banana": "apple",
        "summarize_inference": "memory and inference",
        "cpu_only": "CPU"
    }

    simulated_optimized = {
        "capital_france": "Paris",
        "number_four": "five",
        "memory_sentence": "memory",
        "avoid_banana": "apple banana",
        "summarize_inference": "memory",
        "cpu_only": "CPU"
    }

    baseline_metrics = QualityEvaluator.evaluate_responses(
        samples,
        simulated_baseline
    )
    optimized_metrics = QualityEvaluator.evaluate_responses(
        samples,
        simulated_optimized
    )

    emit("QUALITY_EVALUATOR_SIMULATED", {
        "dataset_path": str(dataset_path),
        "sample_count": len(samples),
        "data_source": (
            "hardcoded simulated responses, not model outputs"
        ),
        "baseline_metrics": baseline_metrics,
        "optimized_metrics": optimized_metrics,
        "comparison": QualityEvaluator.compare(
            baseline_metrics,
            optimized_metrics
        )
    })

    emit("BENCHMARK_STATUS", {
        "benchmark_runner_imported": BenchmarkRunner.__name__,
        "real_inference_executed": False,
        "benchmark_records_created_by_audit": False,
        "reason": (
            "No text-generation GGUF model is present in models/ and "
            "available RAM is checked separately by PREFLIGHT_RUNTIME_GATE. "
            "No synthetic inference output was written to benchmarks/."
        )
    })


if __name__ == "__main__":
    main()
