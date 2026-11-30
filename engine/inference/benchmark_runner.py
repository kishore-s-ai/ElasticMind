import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from engine.evaluation.execution_labels import (
    BLOCKED,
    CLOUD_EXECUTION,
    ESTIMATED,
    ESTIMATED_RESULT,
    FAILED,
    LOCAL_CPU_EXECUTION,
    MEASURED,
    MOCKED,
    MOCK_TEST,
    claim_label_for_status,
    make_execution_context,
    resolve_execution_class
)
from engine.evaluation.response_evaluator import QualityEvaluator
from engine.experiments.provenance import ExperimentProvenanceBuilder
from engine.inference.baseline_engine import BaselineInferenceEngine
from engine.inference.experiment_comparison import ExperimentComparator
from engine.inference.experiment_configs import (
    experiment_pair,
    validate_experiment_pair
)
from engine.inference.preflight import InferencePreflight


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class BenchmarkRunner:
    def __init__(
        self,
        preflight=None,
        inference_engine_factory=None,
        output_dir=None,
        evidence_label=None,
        provenance_builder=None,
        dataset_id="evaluation_set_v1",
        dataset_version="1.0"
    ):
        self.preflight = preflight or InferencePreflight()

        if inference_engine_factory is None:
            self.inference_engine_factory = BaselineInferenceEngine
            self.evidence_label = evidence_label or "REAL_EXECUTION"
        else:
            self.inference_engine_factory = inference_engine_factory
            self.evidence_label = (
                evidence_label or "INJECTED_ENGINE_NOT_CLASSIFIED"
            )

        resolved_class = resolve_execution_class(
            {"evidence_label": self.evidence_label}
        )

        if resolved_class is None:
            resolved_class = (
                LOCAL_CPU_EXECUTION
                if inference_engine_factory is None
                else MOCK_TEST
            )

        if resolved_class == CLOUD_EXECUTION:
            raise ValueError(
                "BenchmarkRunner is local-only; use CloudExperimentAdapter."
            )

        if inference_engine_factory is not None \
                and resolved_class == LOCAL_CPU_EXECUTION:
            raise ValueError(
                "An injected engine cannot be labeled as real local "
                "execution."
            )

        self.execution_class = resolved_class

        if resolved_class == LOCAL_CPU_EXECUTION:
            self.measurement_status = MEASURED
        elif resolved_class == ESTIMATED_RESULT:
            self.measurement_status = ESTIMATED
        else:
            self.measurement_status = MOCKED

        self.claim_label = claim_label_for_status(
            self.measurement_status,
            self.execution_class
        )

        self.provenance_builder = (
            provenance_builder or ExperimentProvenanceBuilder()
        )
        self.dataset_id = dataset_id
        self.dataset_version = dataset_version
        self.output_dir = (
            Path(output_dir) if output_dir else PROJECT_ROOT / "benchmarks"
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_text(value, name):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string.")
        return value.strip()

    @staticmethod
    def _validate_integer(value, name, minimum):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < minimum
        ):
            raise ValueError(
                f"{name} must be an integer >= {minimum}."
            )
        return value

    @staticmethod
    def _validate_number(value, name, minimum):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < minimum
        ):
            raise ValueError(
                f"{name} must be a finite number >= {minimum}."
            )
        return float(value)

    @staticmethod
    def _safe_name(value):
        cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
        cleaned = cleaned.strip("_")[:60]
        return cleaned or "run"

    def _resolve_runtime_settings(
        self,
        threads,
        runtime_settings,
        execution_plan
    ):
        if runtime_settings is None:
            runtime_settings = {}

        if not isinstance(runtime_settings, dict):
            raise ValueError("runtime_settings must be a dictionary.")

        plan_threads = None

        if execution_plan is not None:
            if not isinstance(execution_plan, dict):
                raise ValueError("execution_plan must be a dictionary.")

            if not execution_plan.get("success", True):
                raise ValueError("execution_plan was not successful.")

            if execution_plan.get("gpu_offload"):
                raise ValueError(
                    "GPU offload is not supported by BenchmarkRunner."
                )

            plan_threads = execution_plan.get("cpu_threads")
            if plan_threads is not None:
                threads = self._validate_integer(
                    plan_threads,
                    "execution_plan.cpu_threads",
                    1
                )

        n_gpu_layers = runtime_settings.get("n_gpu_layers", 0)
        n_gpu_layers = self._validate_integer(
            n_gpu_layers,
            "n_gpu_layers",
            0
        )

        if n_gpu_layers != 0:
            raise ValueError(
                "BenchmarkRunner supports CPU-only execution."
            )

        if plan_threads is None and "threads" in runtime_settings:
            threads = self._validate_integer(
                runtime_settings["threads"],
                "runtime_settings.threads",
                1
            )

        return {
            "threads": threads,
            "n_gpu_layers": n_gpu_layers
        }

    def _build_provenance(
        self,
        model_path,
        configuration,
        measurement_status,
        run_id,
        prompt,
        execution_class=None,
        claim_label=None,
        result_source=None
    ):
        resolved_class = execution_class or self.execution_class
        resolved_claim = claim_label or claim_label_for_status(
            measurement_status,
            resolved_class
        )

        if result_source is None:
            result_source = (
                "benchmark_runner_real_engine"
                if self.measurement_status == MEASURED
                else "benchmark_runner_injected_engine"
            )

        provenance_configuration = {
            "name": configuration.get("name"),
            "candidate_id": configuration.get("candidate_id"),
            "generation_settings": configuration.get(
                "generation_settings",
                {}
            ),
            "runtime_settings": configuration.get(
                "runtime_settings",
                {}
            ),
            "execution_plan": configuration.get("execution_plan")
        }

        original_metadata = {
            "run_id": run_id,
            "config_name": configuration.get("name"),
            "prompt": prompt,
            "evidence_label": configuration.get(
                "evidence_label",
                self.evidence_label
            ),
            "model_path": str(model_path),
            "measurement_status": measurement_status,
            "claim_label": resolved_claim
        }

        return self.provenance_builder.build(
            execution_class=resolved_class,
            measurement_status=measurement_status,
            result_source=result_source,
            model_name=Path(model_path).name or str(model_path),
            model_format=Path(model_path).suffix or None,
            model_path=model_path,
            configuration=provenance_configuration,
            environment={
                "backend": configuration.get("backend", "CPU"),
                "runner": "local_benchmark_runner",
                "evidence_label": configuration.get(
                    "evidence_label",
                    self.evidence_label
                )
            },
            dataset_id=self.dataset_id,
            dataset_version=self.dataset_version,
            claim_label=resolved_claim,
            original_metadata=original_metadata
        )

    def save_record(self, record):
        created_at = datetime.now(timezone.utc)
        config_name = record.get("configuration", {}).get(
            "name",
            "run"
        )

        filename = (
            f"{created_at.strftime('%Y%m%dT%H%M%S%fZ')}_"
            f"{self._safe_name(config_name)}.json"
        )

        path = self.output_dir / filename
        record["saved_path"] = str(path)
        path.write_text(
            json.dumps(record, indent=2),
            encoding="utf-8"
        )

        return path

    def run(
        self,
        model_path,
        prompt,
        config_name,
        context_size=512,
        max_tokens=64,
        threads=4,
        candidate_id=None,
        expected_download_gb=0.0,
        generation_settings=None,
        runtime_settings=None,
        execution_plan=None
    ):
        prompt = self._validate_text(prompt, "prompt")
        config_name = self._validate_text(config_name, "config_name")
        context_size = self._validate_integer(
            context_size,
            "context_size",
            128
        )
        max_tokens = self._validate_integer(
            max_tokens,
            "max_tokens",
            1
        )
        threads = self._validate_integer(threads, "threads", 1)
        expected_download_gb = self._validate_number(
            expected_download_gb,
            "expected_download_gb",
            0
        )

        if generation_settings is None:
            generation_settings = {}

        if not isinstance(generation_settings, dict):
            raise ValueError("generation_settings must be a dictionary.")

        generation_settings = dict(generation_settings)
        generation_settings.setdefault("context_size", context_size)
        generation_settings.setdefault("max_tokens", max_tokens)

        context_size = self._validate_integer(
            generation_settings["context_size"],
            "context_size",
            128
        )
        max_tokens = self._validate_integer(
            generation_settings["max_tokens"],
            "max_tokens",
            1
        )

        temperature = generation_settings.get("temperature")
        seed = generation_settings.get("seed")

        if temperature is not None:
            temperature = self._validate_number(
                temperature,
                "temperature",
                0
            )
            generation_settings["temperature"] = temperature

        if seed is not None:
            seed = self._validate_integer(seed, "seed", 0)
            generation_settings["seed"] = seed

        runtime_settings = self._resolve_runtime_settings(
            threads,
            runtime_settings,
            execution_plan
        )
        threads = runtime_settings["threads"]

        model_path = Path(model_path)
        created_at = datetime.now(timezone.utc)
        run_id = (
            "em_"
            + created_at.strftime("%Y%m%dT%H%M%S%fZ")
            + "_"
            + self._safe_name(config_name)
        )

        preflight_result = self.preflight.check(
            model_path=model_path,
            expected_download_gb=expected_download_gb
        )

        configuration = {
            "name": config_name,
            "candidate_id": candidate_id,
            "backend": "CPU",
            "context_size": context_size,
            "max_tokens": max_tokens,
            "threads": threads,
            "generation_settings": generation_settings,
            "runtime_settings": runtime_settings,
            "execution_plan": execution_plan,
            "evidence_label": self.evidence_label
        }

        if not preflight_result.get("allowed"):
            blocked_context = make_execution_context(
                "BLOCKED_BY_PREFLIGHT",
                BLOCKED,
                ESTIMATED_RESULT
            )

            blocked = {
                "schema_version": "1.0",
                "run_id": run_id,
                "created_at_utc": created_at.isoformat(),
                "status": "BLOCKED_BY_PREFLIGHT",
                "success": False,
                "provenance": self._build_provenance(
                    model_path,
                    configuration,
                    BLOCKED,
                    run_id,
                    prompt,
                    execution_class=blocked_context["execution_class"],
                    claim_label=blocked_context["claim_label"],
                    result_source="benchmark_runner_preflight"
                ),
                "configuration": configuration,
                "model": {
                    "path": str(model_path)
                },
                "prompt": prompt,
                "preflight": preflight_result,
                "execution_class": blocked_context["execution_class"],
                "evidence_label": blocked_context["evidence_label"],
                "measurement_status": BLOCKED,
                "claim_label": blocked_context["claim_label"],
                "measurement_labels": blocked_context[
                    "measurement_labels"
                ],
                "execution_plan": execution_plan,
                "runtime_settings": runtime_settings,
                "inference": None,
                "saved_path": None
            }

            self.save_record(blocked)
            return blocked

        memory_before = self.preflight.get_memory_snapshot()
        context = make_execution_context(
            self.evidence_label,
            self.measurement_status,
            self.execution_class
        )

        record = {
            "schema_version": "1.0",
            "run_id": run_id,
            "created_at_utc": created_at.isoformat(),
            "status": "RUNNING",
            "success": False,
            "provenance": self._build_provenance(
                model_path,
                configuration,
                self.measurement_status,
                run_id,
                prompt
            ),
            "configuration": configuration,
            "execution_class": context["execution_class"],
            "evidence_label": context["evidence_label"],
            "measurement_status": self.measurement_status,
            "claim_label": context["claim_label"],
            "measurement_labels": context["measurement_labels"],
            "model": {
                "path": str(model_path)
            },
            "prompt": prompt,
            "preflight": preflight_result,
            "system_memory_before": memory_before,
            "system_memory_after": None,
            "execution_plan": execution_plan,
            "runtime_settings": runtime_settings,
            "inference": None,
            "measurement_notes": [
                "CPU-only run through llama.cpp CLI.",
                "Sampled process RSS is not guaranteed to capture "
                "the absolute peak.",
                "Model load time is recorded only if the runtime reports it."
            ],
            "saved_path": None
        }

        if self.measurement_status != MEASURED:
            record["measurement_notes"].append(
                "This is not measured model execution."
            )

        if model_path.is_file():
            size_bytes = model_path.stat().st_size
            record["model"]["file_size_bytes"] = size_bytes
            record["model"]["file_size_gb"] = round(
                size_bytes / (1024 ** 3),
                4
            )
        else:
            record["model"]["file_size_bytes"] = None
            record["model"]["file_size_gb"] = None

        try:
            engine = self.inference_engine_factory(model_path)

            inference_result = engine.run(
                prompt=prompt,
                context_size=context_size,
                max_tokens=max_tokens,
                threads=threads,
                temperature=temperature,
                seed=seed,
                n_gpu_layers=runtime_settings["n_gpu_layers"]
            )

            record["system_memory_after"] = (
                self.preflight.get_memory_snapshot()
            )
            record["inference"] = inference_result
            record["status"] = "COMPLETED"
            record["success"] = True

        except Exception as error:
            failure_context = make_execution_context(
                self.evidence_label,
                FAILED,
                self.execution_class
            )

            record["system_memory_after"] = (
                self.preflight.get_memory_snapshot()
            )
            record["status"] = "FAILED"
            record["success"] = False
            record["execution_class"] = failure_context["execution_class"]
            record["evidence_label"] = failure_context["evidence_label"]
            record["measurement_status"] = FAILED
            record["claim_label"] = failure_context["claim_label"]
            record["measurement_labels"] = failure_context[
                "measurement_labels"
            ]
            record["error_type"] = type(error).__name__
            record["error_message"] = str(error)
            record["provenance"] = self._build_provenance(
                model_path,
                configuration,
                FAILED,
                run_id,
                prompt,
                claim_label=failure_context["claim_label"]
            )

        self.save_record(record)

        return record

    def run_experiment_pair(
        self,
        model_path,
        prompts,
        pair=None,
        candidate_id=None,
        execution_plan=None,
        quality_evaluator=None,
        evaluation_samples=None,
        evaluation_dataset_path=None
    ):
        if isinstance(prompts, str) or not isinstance(prompts, (list, tuple)):
            raise ValueError("prompts must be a list of non-empty strings.")

        if not prompts:
            raise ValueError("prompts must contain at least one prompt.")

        for prompt in prompts:
            self._validate_text(prompt, "prompt")

        if evaluation_dataset_path is not None:
            evaluation_samples = QualityEvaluator.load_dataset(
                evaluation_dataset_path
            )

        if evaluation_samples is not None \
                and not isinstance(evaluation_samples, list):
            raise ValueError("evaluation_samples must be a list.")

        pair = pair or experiment_pair()
        pair_validation = validate_experiment_pair(pair)
        comparator = ExperimentComparator(self.output_dir)
        created_at = datetime.now(timezone.utc)
        context = make_execution_context(
            self.evidence_label,
            self.measurement_status,
            self.execution_class
        )

        report = {
            "schema_version": "1.0",
            "comparison_id": "experiment_pair_report",
            "created_at_utc": created_at.isoformat(),
            "measurement_type": "paired_benchmark_experiment",
            "execution_class": context["execution_class"],
            "evidence_label": context["evidence_label"],
            "measurement_status": self.measurement_status,
            "claim_label": context["claim_label"],
            "model": {
                "path": str(model_path)
            },
            "prompts": list(prompts),
            "experiment_pair": pair,
            "pair_validation": pair_validation,
            "runs": [],
            "comparisons": [],
            "quality_evaluation": None,
            "success": False,
            "status": "NOT_STARTED",
            "saved_path": None,
            "claim_limit": (
                "No optimization gain is claimed until completed real "
                "execution records, reproducible metrics, and measured "
                "quality evaluation all exist."
            )
        }

        if not pair_validation["valid"]:
            report["status"] = "INVALID_EXPERIMENT_PAIR"
            comparator.save_report(report)
            return report

        baseline = pair["baseline"]
        optimized = pair["optimized"]

        for prompt in prompts:
            baseline_record = self.run(
                model_path=model_path,
                prompt=prompt,
                config_name=baseline["name"],
                context_size=baseline["generation_settings"][
                    "context_size"
                ],
                max_tokens=baseline["generation_settings"]["max_tokens"],
                threads=baseline["runtime_settings"]["threads"],
                candidate_id=candidate_id,
                generation_settings=baseline["generation_settings"],
                runtime_settings=baseline["runtime_settings"],
                execution_plan=execution_plan
            )

            optimized_record = self.run(
                model_path=model_path,
                prompt=prompt,
                config_name=optimized["name"],
                context_size=optimized["generation_settings"][
                    "context_size"
                ],
                max_tokens=optimized["generation_settings"]["max_tokens"],
                threads=optimized["runtime_settings"]["threads"],
                candidate_id=candidate_id,
                generation_settings=optimized["generation_settings"],
                runtime_settings=optimized["runtime_settings"],
                execution_plan=execution_plan
            )

            comparison = comparator.compare(
                baseline_record,
                optimized_record,
                comparison_id=(
                    f"{baseline['name']}_vs_{optimized['name']}"
                )
            )

            report["runs"].append({
                "prompt": prompt,
                "baseline": baseline_record,
                "optimized": optimized_record
            })
            report["comparisons"].append(comparison)

        all_comparisons_valid = all(
            item["success"] for item in report["comparisons"]
        )

        if evaluation_samples:
            evaluator = quality_evaluator or QualityEvaluator
            baseline_records = [
                item["baseline"] for item in report["runs"]
            ]
            optimized_records = [
                item["optimized"] for item in report["runs"]
            ]
            baseline_quality = evaluator.evaluate_records(
                evaluation_samples,
                baseline_records
            )
            optimized_quality = evaluator.evaluate_records(
                evaluation_samples,
                optimized_records
            )
            quality_comparison = evaluator.compare(
                baseline_quality,
                optimized_quality
            )

            if self.measurement_status == MEASURED:
                quality_claim = "MEASURED_DATASET_QUALITY_EVALUATION"
            else:
                quality_claim = "MOCK_TEST_QUALITY_EVALUATION"

            quality_comparison["execution_class"] = context[
                "execution_class"
            ]
            quality_comparison["claim_label"] = quality_claim
            quality_comparison["claim_limit"] = (
                "Applies only to the supplied dataset and captured "
                "engine outputs."
            )

            report["quality_evaluation"] = {
                "dataset_sample_count": len(evaluation_samples),
                "baseline": baseline_quality,
                "optimized": optimized_quality,
                "comparison": quality_comparison
            }

        report["success"] = all_comparisons_valid
        report["status"] = (
            "PAIRED_EXPERIMENT_COMPLETED"
            if all_comparisons_valid
            else "PAIRED_EXPERIMENT_INCOMPLETE"
        )
        report["claim_label"] = (
            context["claim_label"]
            if all_comparisons_valid
            else "INCOMPLETE_RESULTS"
        )

        comparator.save_report(report)
        return report


def main():
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Run a gated CPU benchmark and save structured JSON."
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--config-name", default="baseline_cpu")
    parser.add_argument("--context-size", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--candidate-id", default=None)
    parser.add_argument("--expected-download-gb", type=float, default=0.0)

    args = parser.parse_args()

    runner = BenchmarkRunner()

    result = runner.run(
        model_path=args.model_path,
        prompt=args.prompt,
        config_name=args.config_name,
        context_size=args.context_size,
        max_tokens=args.max_tokens,
        threads=args.threads,
        candidate_id=args.candidate_id,
        expected_download_gb=args.expected_download_gb
    )

    print(json.dumps(result, indent=2))

    if not result["success"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
