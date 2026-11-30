import json
import re
from datetime import datetime, timezone
from pathlib import Path

from engine.experiments.reproducibility import ReproducibilityValidator
from engine.evaluation.execution_labels import (
    CLOUD_EXECUTION,
    COMPARABLE_MEASUREMENT_STATUSES,
    ESTIMATED_RESULT,
    MEASURED,
    MOCKED,
    MOCK_TEST,
    PREPARED_NOT_EXECUTED,
    resolve_execution_class,
    resolve_measurement_status,
    validate_execution_labels
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ExperimentComparator:
    def __init__(
        self,
        output_dir=None,
        reproducibility_validator=None,
        require_provenance=False
    ):
        self.reproducibility_validator = (
            reproducibility_validator or ReproducibilityValidator()
        )
        self.require_provenance = require_provenance
        self.output_dir = (
            Path(output_dir) if output_dir else PROJECT_ROOT / "benchmarks"
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_name(value):
        cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))
        cleaned = cleaned.strip("_")[:60]
        return cleaned or "comparison"

    @staticmethod
    def _is_number(value):
        return (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
        )

    def save_report(self, report):
        created_at = datetime.now(timezone.utc)
        filename = (
            f"{created_at.strftime('%Y%m%dT%H%M%S%fZ')}_"
            f"{self._safe_name(report.get('comparison_id', 'comparison'))}"
            ".json"
        )
        path = self.output_dir / filename
        report["saved_path"] = str(path)
        path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )
        return path

    def validate_pair(self, baseline_record, optimized_record):
        reasons = []

        for label, record in (
            ("baseline", baseline_record),
            ("optimized", optimized_record)
        ):
            if not isinstance(record, dict):
                reasons.append(f"{label} record is not a dictionary.")
                continue

            if not record.get("success") or \
                    record.get("status") != "COMPLETED":
                reasons.append(f"{label} record is not a completed run.")

            inference = record.get("inference")
            if not isinstance(inference, dict):
                reasons.append(f"{label} record has no inference result.")
                continue

            for metric_name in (
                "elapsed_seconds",
                "generated_tokens",
                "tokens_per_second",
                "peak_sampled_process_ram_mb"
            ):
                value = inference.get(metric_name)
                if not self._is_number(value):
                    reasons.append(
                        f"{label} record has invalid {metric_name}."
                    )

            runtime = inference.get("runtime")
            if not isinstance(runtime, dict):
                reasons.append(f"{label} record has no runtime metrics.")
            else:
                for metric_name in (
                    "cpu_usage_percent_average",
                    "available_ram_gb_minimum",
                    "used_ram_gb_maximum"
                ):
                    if not self._is_number(runtime.get(metric_name)):
                        reasons.append(
                            f"{label} record has invalid runtime "
                            f"metric {metric_name}."
                        )

            for label_reason in validate_execution_labels(record):
                reasons.append(
                    f"{label} record label conflict: {label_reason}"
                )

        if reasons:
            return {
                "valid": False,
                "reasons": reasons
            }

        baseline_status = resolve_measurement_status(baseline_record)
        optimized_status = resolve_measurement_status(optimized_record)

        if baseline_status != optimized_status:
            reasons.append("Measurement statuses are not identical.")

        if baseline_status not in COMPARABLE_MEASUREMENT_STATUSES:
            reasons.append(
                "Only measured or explicitly mocked results can be compared."
            )

        baseline_model = baseline_record["model"].get("path")
        optimized_model = optimized_record["model"].get("path")
        if baseline_model != optimized_model:
            reasons.append("Model paths are not identical.")

        if baseline_record.get("prompt") != optimized_record.get("prompt"):
            reasons.append("Prompts are not identical.")

        baseline_generation = \
            baseline_record["configuration"].get("generation_settings", {})
        optimized_generation = \
            optimized_record["configuration"].get("generation_settings", {})

        for setting in (
            "context_size",
            "max_tokens",
            "temperature",
            "seed"
        ):
            if baseline_generation.get(setting) != \
                    optimized_generation.get(setting):
                reasons.append(
                    f"Generation setting {setting} is not identical."
                )

        if baseline_record["configuration"].get("backend") != \
                optimized_record["configuration"].get("backend"):
            reasons.append("Backends are not identical.")

        evidence_labels = {
            baseline_record.get("evidence_label"),
            optimized_record.get("evidence_label")
        }

        if len(evidence_labels) == 1:
            evidence_label = next(iter(evidence_labels))
        else:
            evidence_label = "MIXED_OR_UNKNOWN"
            reasons.append("Evidence labels are mixed or missing.")

        baseline_execution_class = resolve_execution_class(baseline_record)
        optimized_execution_class = resolve_execution_class(optimized_record)

        if baseline_execution_class is None or \
                optimized_execution_class is None:
            reasons.append("Execution class is missing or unclassified.")

        if baseline_execution_class != optimized_execution_class:
            reasons.append(
                "Execution classes are not identical; local, cloud, mock "
                "and estimated results cannot be compared together."
            )

        if baseline_execution_class == ESTIMATED_RESULT or \
                optimized_execution_class == ESTIMATED_RESULT:
            reasons.append(
                "Estimated results cannot be used as measured comparisons."
            )

        has_provenance = (
            isinstance(baseline_record.get("provenance"), dict)
            and isinstance(optimized_record.get("provenance"), dict)
        )

        reproducibility = None
        if self.require_provenance or has_provenance:
            reproducibility = self.reproducibility_validator.validate_pair(
                baseline_record,
                optimized_record
            )

            for reason in reproducibility["reasons"]:
                reasons.append(f"PROVENANCE: {reason}")

        return {
            "valid": not reasons,
            "reasons": reasons,
            "evidence_label": evidence_label,
            "execution_class": baseline_execution_class,
            "measurement_status": baseline_status,
            "model_path": baseline_model,
            "prompt": baseline_record.get("prompt"),
            "generation_settings": baseline_generation,
            "reproducibility": reproducibility
        }

    def compare(
        self,
        baseline_record,
        optimized_record,
        comparison_id="baseline_vs_optimized"
    ):
        validation = self.validate_pair(
            baseline_record,
            optimized_record
        )

        execution_class = validation.get("execution_class")
        measurement_status = validation.get("measurement_status")

        if execution_class == CLOUD_EXECUTION:
            claim_limit = (
                "Cloud execution comparison. Never present as local "
                "laptop CPU performance."
            )
        elif measurement_status == MOCKED:
            claim_limit = (
                "Mock comparison. It is not measured model execution."
            )
        else:
            claim_limit = (
                "No optimization gain is claimed unless both source "
                "records are valid execution records of the same class."
            )

        if not validation["valid"]:
            claim_label = "INVALID_COMPARISON"
        elif measurement_status == MOCKED:
            claim_label = "MOCK_TEST_COMPARISON"
        elif execution_class == CLOUD_EXECUTION \
                and measurement_status == MEASURED:
            claim_label = "CLOUD_EXECUTION_MEASURED"
        elif measurement_status == MEASURED:
            claim_label = "MEASURED_FROM_SUPPLIED_RECORDS"
        else:
            claim_label = "UNVERIFIED_COMPARISON"

        report = {
            "schema_version": "1.0",
            "comparison_id": comparison_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "measurement_type": "record_based_benchmark_comparison",
            "execution_class": validation.get(
                "execution_class",
                "UNCLASSIFIED_EXECUTION"
            ),
            "evidence_label": validation.get(
                "evidence_label",
                "UNKNOWN"
            ),
            "measurement_status": measurement_status or "UNKNOWN",
            "claim_label": claim_label,
            "reproducibility_report": None,
            "quality_evaluation": None,
            "same_model": None,
            "same_prompt": None,
            "same_generation_settings": None,
            "metrics": None,
            "validation": validation,
            "baseline_run_id": baseline_record.get("run_id"),
            "optimized_run_id": optimized_record.get("run_id"),
            "saved_path": None,
            "claim_limit": claim_limit
        }

        if isinstance(validation.get("reproducibility"), dict):
            report["reproducibility_report"] = (
                self.reproducibility_validator.build_report(
                    baseline_record,
                    optimized_record
                )
            )

        if not validation["valid"]:
            report["status"] = "INVALID_COMPARISON"
            report["success"] = False
            self.save_report(report)
            return report

        baseline_inference = baseline_record["inference"]
        optimized_inference = optimized_record["inference"]
        baseline_runtime = baseline_inference["runtime"]
        optimized_runtime = optimized_inference["runtime"]

        baseline_elapsed = baseline_inference["elapsed_seconds"]
        optimized_elapsed = optimized_inference["elapsed_seconds"]
        baseline_tps = baseline_inference["tokens_per_second"]
        optimized_tps = optimized_inference["tokens_per_second"]

        latency_change_percent = (
            round(
                (optimized_elapsed - baseline_elapsed)
                / baseline_elapsed * 100,
                2
            )
            if baseline_elapsed > 0 else None
        )

        throughput_change_percent = (
            round(
                (optimized_tps - baseline_tps)
                / baseline_tps * 100,
                2
            )
            if baseline_tps > 0 else None
        )

        peak_ram_delta_mb = round(
            optimized_inference["peak_sampled_process_ram_mb"]
            - baseline_inference["peak_sampled_process_ram_mb"],
            2
        )

        cpu_average_delta = round(
            optimized_runtime["cpu_usage_percent_average"]
            - baseline_runtime["cpu_usage_percent_average"],
            2
        )

        available_ram_min_delta_gb = round(
            optimized_runtime["available_ram_gb_minimum"]
            - baseline_runtime["available_ram_gb_minimum"],
            3
        )

        report["status"] = "COMPARISON_COMPLETED"
        report["success"] = True
        report["same_model"] = True
        report["same_prompt"] = True
        report["same_generation_settings"] = True
        report["metrics"] = {
            "baseline_elapsed_seconds": baseline_elapsed,
            "optimized_elapsed_seconds": optimized_elapsed,
            "latency_change_percent": latency_change_percent,
            "baseline_tokens_per_second": baseline_tps,
            "optimized_tokens_per_second": optimized_tps,
            "throughput_change_percent": throughput_change_percent,
            "baseline_generated_tokens":
                baseline_inference["generated_tokens"],
            "optimized_generated_tokens":
                optimized_inference["generated_tokens"],
            "baseline_peak_sampled_process_ram_mb":
                baseline_inference["peak_sampled_process_ram_mb"],
            "optimized_peak_sampled_process_ram_mb":
                optimized_inference["peak_sampled_process_ram_mb"],
            "peak_process_ram_delta_mb": peak_ram_delta_mb,
            "baseline_cpu_usage_percent_average":
                baseline_runtime["cpu_usage_percent_average"],
            "optimized_cpu_usage_percent_average":
                optimized_runtime["cpu_usage_percent_average"],
            "cpu_usage_average_delta": cpu_average_delta,
            "baseline_available_ram_gb_minimum":
                baseline_runtime["available_ram_gb_minimum"],
            "optimized_available_ram_gb_minimum":
                optimized_runtime["available_ram_gb_minimum"],
            "available_ram_minimum_delta_gb":
                available_ram_min_delta_gb,
            "output_exact_match": (
                baseline_inference.get("output")
                == optimized_inference.get("output")
            )
        }

        self.save_report(report)
        return report
