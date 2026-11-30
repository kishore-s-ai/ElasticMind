import math
from datetime import datetime, timezone
from pathlib import Path

from engine.analysis.cohort import classify_cohort, validate_cohort
from engine.evaluation.execution_labels import (
    LOCAL_CPU_EXECUTION,
    MOCK_TEST,
    MEASURED
)
from engine.evaluation.waqb_quality import attach_quality_to_records
from engine.experiments.waqb_config import (
    ABLATIONS,
    default_configurations,
    select_ablation_configuration,
    validate_configuration
)
from engine.experiments.waqb_dataset import (
    dataset_summary,
    load_raw_dataset,
    validate_dataset
)
from engine.memory.memory_manager import DynamicMemoryManager
from engine.scheduler.execution_scheduler import AdaptiveExecutionScheduler
from engine.workload.schema import normalize_workload


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class WaqbRunError(ValueError):
    pass


class MockPreflight:
    def __init__(self, available_ram_gb=8.0):
        self.available_ram_gb = float(available_ram_gb)

    def check(self, model_path=None, expected_download_gb=0.0):
        return {
            "allowed": True,
            "status": "MOCK_PREFLIGHT_NOT_SAFETY_BYPASS",
            "action": "ALLOW_MOCK_TEST_ONLY",
            "model_path": str(model_path) if model_path else None,
            "expected_download_gb": float(expected_download_gb),
            "required_available_ram_gb": 0.0,
            "available_ram_gb": self.available_ram_gb,
            "reasons": [
                "Mock preflight is not a safety bypass and applies "
                "only to injected mock engines."
            ]
        }

    def get_memory_snapshot(self):
        return {
            "total_ram_gb": 8.0,
            "available_ram_gb": self.available_ram_gb,
            "used_ram_gb": 8.0 - self.available_ram_gb,
            "available_ram_percent": self.available_ram_gb / 8.0 * 100.0
        }


class DeterministicMockInferenceEngine:
    def __init__(self, model_path):
        self.model_path = Path(model_path)

    def run(
        self,
        prompt,
        context_size,
        max_tokens,
        threads,
        temperature=None,
        seed=None,
        n_gpu_layers=0
    ):
        words = len(str(prompt).split())
        generated_tokens = max(1, min(max_tokens, words + 1))
        elapsed = round(0.001 + (words % 25) * 0.0001, 6)
        return {
            "success": True,
            "output": (
                "MOCK_OUTPUT " + " ".join(str(prompt).split()[:12])
            ),
            "elapsed_seconds": elapsed,
            "generated_tokens": generated_tokens,
            "tokens_per_second": round(generated_tokens / elapsed, 2),
            "ttft_ms": round(elapsed * 1000 / 2, 3),
            "first_token_ms": round(elapsed * 1000 / 2, 3),
            "peak_sampled_process_ram_mb": round(
                96.0 + context_size * 0.01 + threads * 0.5,
                2
            ),
            "runtime": {
                "cpu_usage_percent_average": 5.0,
                "available_ram_gb_minimum": 7.5,
                "used_ram_gb_maximum": 0.5,
                "measurement_type": "MOCK_TEST"
            },
            "measurement_type": "MOCK_TEST"
        }


class WaqbExperimentRunner:
    def __init__(
        self,
        benchmark_runner,
        model_path=None,
        dataset_path=None,
        configurations=None,
        repetitions=1,
        warmup_runs=0,
        seed=42,
        allow_real_inference=False,
        sample_limit=None,
        configuration_limit=None,
        ablations=None,
        scheduler=None,
        memory_manager=None,
        estimated_memory_gb=0.5,
        logical_cores=8,
        quality_floor=None,
        max_latency_ms=None,
        max_memory_mb=None,
        dataset_id="waqb_evaluation_v1",
        dataset_version="1.0"
    ):
        if not hasattr(benchmark_runner, "run"):
            raise WaqbRunError(
                "benchmark_runner must provide a run() method."
            )

        if (
            isinstance(repetitions, bool)
            or not isinstance(repetitions, int)
            or repetitions < 1
        ):
            raise WaqbRunError("repetitions must be a positive integer.")

        if (
            isinstance(warmup_runs, bool)
            or not isinstance(warmup_runs, int)
            or warmup_runs < 0
        ):
            raise WaqbRunError("warmup_runs must be a non-negative integer.")

        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or seed < 0
        ):
            raise WaqbRunError("seed must be a non-negative integer.")

        if (
            isinstance(estimated_memory_gb, bool)
            or not isinstance(estimated_memory_gb, (int, float))
            or not math.isfinite(estimated_memory_gb)
            or estimated_memory_gb <= 0
        ):
            raise WaqbRunError(
                "estimated_memory_gb must be a positive finite number."
            )

        for name, value in (
            ("quality_floor", quality_floor),
            ("max_latency_ms", max_latency_ms),
            ("max_memory_mb", max_memory_mb)
        ):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise WaqbRunError(f"{name} must be non-negative or None.")

        if ablations is None:
            ablations = list(ABLATIONS)

        if not isinstance(ablations, (list, tuple)) or not ablations:
            raise WaqbRunError("ablations must be a non-empty list.")

        for ablation in ablations:
            if ablation not in ABLATIONS:
                raise WaqbRunError(f"Unknown ablation: {ablation}")

        self.benchmark_runner = benchmark_runner
        self.model_path = Path(model_path) if model_path else Path(
            "mock_model.gguf"
        )
        self.dataset_path = dataset_path
        self.configurations = (
            default_configurations()
            if configurations is None
            else list(configurations)
        )

        for configuration in self.configurations:
            reasons = validate_configuration(configuration)
            if reasons:
                raise WaqbRunError("; ".join(reasons))

        if sample_limit is not None and (
            isinstance(sample_limit, bool)
            or not isinstance(sample_limit, int)
            or sample_limit < 1
        ):
            raise WaqbRunError(
                "sample_limit must be a positive integer or None."
            )

        self.repetitions = repetitions
        self.warmup_runs = min(warmup_runs, repetitions)
        self.seed = seed
        self.allow_real_inference = allow_real_inference
        self.sample_limit = sample_limit
        self.configuration_limit = configuration_limit
        self.ablations = list(ablations)
        self.scheduler = scheduler or AdaptiveExecutionScheduler(
            max_cpu_threads=logical_cores,
            safety_reserve_gb=0.5
        )
        self.memory_manager = memory_manager or DynamicMemoryManager()
        self.estimated_memory_gb = float(estimated_memory_gb)
        self.logical_cores = logical_cores
        self.quality_floor = quality_floor
        self.max_latency_ms = max_latency_ms
        self.max_memory_mb = max_memory_mb
        self.dataset_id = dataset_id
        self.dataset_version = dataset_version

        self.is_real = (
            getattr(self.benchmark_runner, "execution_class", None)
            == LOCAL_CPU_EXECUTION
            and getattr(self.benchmark_runner, "measurement_status", None)
            == MEASURED
        )

        if self.is_real and not self.allow_real_inference:
            raise WaqbRunError(
                "Real local execution was supplied without "
                "allow_real_inference=True."
            )

        if self.allow_real_inference and not self.is_real:
            raise WaqbRunError(
                "Real inference was requested but BenchmarkRunner is not "
                "configured for measured local execution."
            )

    def _limited_configurations(self):
        configurations = list(self.configurations)
        if self.configuration_limit is not None:
            if (
                isinstance(self.configuration_limit, bool)
                or not isinstance(self.configuration_limit, int)
                or self.configuration_limit < 1
            ):
                raise WaqbRunError(
                    "configuration_limit must be a positive integer or None."
                )
            configurations = configurations[:self.configuration_limit]
        return configurations

    def _ordered_indices(self, count, repetition):
        if count <= 0:
            return []
        return [
            (index + repetition) % count
            for index in range(count)
        ]

    def _build_workload(self, sample):
        return normalize_workload({
            "workload_id": sample["sample_id"],
            "prompt": sample["prompt"],
            "task_class": sample.get("task_class"),
            "required_terms": sample.get("required_terms", []),
            "forbidden_terms": sample.get("forbidden_terms", []),
            "latency_budget_ms": sample.get("latency_budget_ms"),
            "max_output_tokens": sample.get("max_output_tokens")
        })

    def _create_execution_plan(self):
        snapshot = self.benchmark_runner.preflight.get_memory_snapshot()
        available = snapshot.get("available_ram_gb", 0.0)
        return self.scheduler.create_execution_plan(
            logical_cores=self.logical_cores,
            available_memory_gb=available,
            estimated_required_memory_gb=self.estimated_memory_gb
        )

    def _allocate(self, task_name):
        result = self.memory_manager.allocate(
            task_name,
            self.estimated_memory_gb
        )
        return {
            "estimate_only": True,
            "does_not_reserve_os_ram": True,
            "result": result
        }

    def _release(self, task_name):
        return self.memory_manager.release(task_name)

    def _run_one(
        self,
        sample,
        configuration,
        ablation,
        repetition,
        order_position,
        phase,
        selection_basis
    ):
        workload = self._build_workload(sample)
        task_name = (
            f"{ablation}_{sample['sample_id']}_"
            f"{configuration['name']}_{repetition}_{order_position}"
        )
        plan = self._create_execution_plan()
        ledger = self._allocate(task_name)

        if self.is_real and not plan.get("success"):
            self._release(task_name)
            raise WaqbRunError(
                f"Execution plan failed before real inference: "
                f"{plan.get('reason')}"
            )

        generation_settings = dict(configuration.get("generation_settings"))
        generation_settings.setdefault("context_size",
                                       configuration["context_size"])
        generation_settings.setdefault("max_tokens",
                                      configuration["max_tokens"])

        try:
            record = self.benchmark_runner.run(
                model_path=self.model_path,
                prompt=sample["prompt"],
                config_name=configuration["name"],
                context_size=configuration["context_size"],
                max_tokens=configuration["max_tokens"],
                threads=configuration["threads"],
                candidate_id=configuration.get("candidate_id"),
                expected_download_gb=0.0,
                generation_settings=generation_settings,
                runtime_settings=configuration.get("runtime_settings", {}),
                execution_plan=plan
            )
        finally:
            self._release(task_name)

        record["workload"] = {
            "sample_id": sample["sample_id"],
            "task_class": workload["task_class"],
            "prompt_chars": len(sample["prompt"]),
            "dataset_version": self.dataset_version
        }
        record["experiment"] = {
            "ablation": ablation,
            "phase": phase,
            "repetition": repetition,
            "order_position": order_position,
            "configuration_name": configuration["name"],
            "selection_basis": selection_basis,
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "randomization": "reproducible_rotation",
            "seed": self.seed
        }
        record["execution_plan"] = plan
        record["planning_memory_ledger"] = ledger

        if phase == "MEASURED":
            attached = attach_quality_to_records([sample], [record])
            if attached:
                record = attached[0]
        else:
            record["quality"] = None

        return record

    def _run_sweep(self, samples, configurations):
        measured_records = []
        warmup_records = []
        position = 0

        for repetition in range(self.repetitions):
            order = self._ordered_indices(len(configurations), repetition)

            for phase in ("WARMUP", "MEASURED"):
                if phase == "WARMUP" and repetition >= self.warmup_runs:
                    continue

                for config_index in order:
                    configuration = configurations[config_index]
                    for sample in samples:
                        record = self._run_one(
                            sample=sample,
                            configuration=configuration,
                            ablation="exploration",
                            repetition=repetition,
                            order_position=position,
                            phase=phase,
                            selection_basis="FULL_CONFIGURATION_SWEEP"
                        )
                        position += 1
                        if phase == "WARMUP":
                            warmup_records.append(record)
                        else:
                            measured_records.append(record)

        return measured_records, warmup_records

    def _run_ablation(
        self,
        ablation,
        samples,
        configurations,
        calibration_records
    ):
        selections = []

        for sample in samples:
            workload = self._build_workload(sample)
            selection = select_ablation_configuration(
                ablation=ablation,
                workload=workload,
                configurations=configurations,
                calibration_records=calibration_records,
                quality_floor=self.quality_floor,
                max_latency_ms=self.max_latency_ms,
                max_memory_mb=self.max_memory_mb
            )
            selections.append((sample, selection))

        records = []
        warmup_records = []
        position = 0

        for repetition in range(self.repetitions):
            order = self._ordered_indices(len(selections), repetition)

            for phase in ("WARMUP", "MEASURED"):
                if phase == "WARMUP" and repetition >= self.warmup_runs:
                    continue

                for selection_index in order:
                    sample, selection = selections[selection_index]
                    record = self._run_one(
                        sample=sample,
                        configuration=selection["configuration"],
                        ablation=ablation,
                        repetition=repetition,
                        order_position=position,
                        phase=phase,
                        selection_basis=selection["selection_basis"]
                    )
                    position += 1
                    if phase == "WARMUP":
                        warmup_records.append(record)
                    else:
                        records.append(record)

        return {
            "status": "COMPLETED",
            "selection_bases": [
                item[1]["selection_basis"] for item in selections
            ],
            "records": records
        }, warmup_records

    def run(self):
        samples = load_raw_dataset(self.dataset_path)
        reasons = validate_dataset(samples)
        if reasons:
            raise WaqbRunError("; ".join(reasons))

        if self.sample_limit is not None:
            samples = samples[:self.sample_limit]

        configurations = self._limited_configurations()
        preflight_result = self.benchmark_runner.preflight.check(
            model_path=self.model_path,
            expected_download_gb=0.0
        )

        result = {
            "schema_version": "1.0",
            "experiment_id": "waqb_pi_"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "measurement_type": (
                "measured_local_cpu_execution"
                if self.is_real
                else "mock_test_execution"
            ),
            "execution_class": (
                LOCAL_CPU_EXECUTION if self.is_real else MOCK_TEST
            ),
            "dataset": dataset_summary(samples),
            "configuration_count": len(configurations),
            "repetitions": self.repetitions,
            "warmup_runs": self.warmup_runs,
            "seed": self.seed,
            "quality_floor": self.quality_floor,
            "max_latency_ms": self.max_latency_ms,
            "max_memory_mb": self.max_memory_mb,
            "preflight": preflight_result,
            "model_path": str(self.model_path),
            "exploration": None,
            "ablations": {},
            "warmup_records": [],
            "status": None,
            "success": False,
            "evidence_validation": None,
            "limitations": []
        }

        if self.is_real and not preflight_result.get("allowed"):
            result["status"] = "BLOCKED_BY_PREFLIGHT"
            result["limitations"].append(
                "Real inference was not executed because preflight blocked it."
            )
            return result

        exploration_records, warmups = self._run_sweep(
            samples,
            configurations
        )
        result["exploration"] = {
            "status": "COMPLETED",
            "records": exploration_records
        }
        result["warmup_records"].extend(warmups)

        for ablation in self.ablations:
            ablation_result, ablation_warmups = self._run_ablation(
                ablation,
                samples,
                configurations,
                exploration_records
            )
            result["ablations"][ablation] = ablation_result
            result["warmup_records"].extend(ablation_warmups)

        measured_records = list(exploration_records)
        for ablation_result in result["ablations"].values():
            measured_records.extend(ablation_result["records"])

        validation = validate_cohort(measured_records)
        result["evidence_validation"] = {
            "cohort_class": classify_cohort(measured_records),
            "validation": validation
        }

        result["status"] = (
            "COMPLETED_REAL_MEASURED"
            if self.is_real
            else "COMPLETED_MOCK_TEST"
        )
        result["success"] = True
        result["limitations"].extend([
            "Sampled process RSS does not guarantee absolute peak memory.",
            "TTFT is reported only when the runtime supplies a TTFT field.",
            "Quality applies only to the supplied deterministic dataset.",
            "No novelty claim is made without a literature review.",
            "Planning memory ledgers are logical only and do not reserve RAM."
        ])

        if not self.is_real:
            result["limitations"].append(
                "Mock trials are not measured model execution and cannot "
                "support performance claims."
            )

        return result
