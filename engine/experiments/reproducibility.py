import json
import re
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from engine.evaluation.execution_labels import (
    COMPARABLE_MEASUREMENT_STATUSES,
    ESTIMATED_RESULT,
    EXECUTION_CLASSES,
    MEASURED,
    MEASUREMENT_STATUSES,
    MOCK_TEST,
    PREPARED_NOT_EXECUTED,
    validate_execution_labels
)
from engine.experiments.provenance import UNSPECIFIED, hash_configuration


DEFAULT_MUTABLE_SETTINGS = {
    "name",
    "runtime_settings.threads"
}


class ReproducibilityValidator:
    def __init__(self, mutable_settings=None):
        self.mutable_settings = (
            set(mutable_settings)
            if mutable_settings is not None
            else set(DEFAULT_MUTABLE_SETTINGS)
        )

    @staticmethod
    def _flatten(value, prefix=""):
        flattened = {}

        if not isinstance(value, dict):
            flattened[prefix] = value
            return flattened

        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(item, dict):
                flattened.update(
                    ReproducibilityValidator._flatten(item, path)
                )
            else:
                flattened[path] = item

        return flattened

    @staticmethod
    def _safe_name(value):
        cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))
        cleaned = cleaned.strip("_")[:60]
        return cleaned or "experiment_report"

    def validate_manifest(self, manifest):
        reasons = []
        checks = {}

        if not isinstance(manifest, dict):
            return {
                "valid": False,
                "can_compare": False,
                "reasons": ["Manifest must be a dictionary."],
                "checks": checks,
                "original_metadata": None
            }

        provenance = manifest.get("provenance")

        if not isinstance(provenance, dict):
            return {
                "valid": False,
                "can_compare": False,
                "reasons": ["Missing provenance."],
                "checks": {"provenance_present": False},
                "original_metadata": deepcopy(manifest)
            }

        required_fields = (
            "experiment_id",
            "created_at_utc",
            "execution_class",
            "execution_label",
            "measurement_status",
            "result_provenance",
            "model",
            "configuration",
            "configuration_hash",
            "environment",
            "hardware_metadata",
            "dataset"
        )

        for field in required_fields:
            if field not in provenance or provenance[field] is None:
                reasons.append(f"Missing provenance field: {field}.")

        checks["required_fields_present"] = not any(
            "Missing provenance field" in reason for reason in reasons
        )

        execution_class = provenance.get("execution_class")
        execution_label = provenance.get("execution_label")

        if execution_class not in EXECUTION_CLASSES:
            reasons.append("Invalid execution class.")

        if execution_label != execution_class:
            reasons.append("Execution label does not match execution class.")

        checks["strict_execution_label"] = (
            execution_label == execution_class
            and execution_class in EXECUTION_CLASSES
        )

        measurement_status = provenance.get("measurement_status")
        if measurement_status not in MEASUREMENT_STATUSES:
            reasons.append("Invalid measurement status.")

        result_provenance = provenance.get("result_provenance")
        if not isinstance(result_provenance, dict):
            reasons.append("Missing result provenance.")
        else:
            if result_provenance.get("is_measured") is True and \
                    measurement_status != MEASURED:
                reasons.append(
                    "Estimated or mocked result is labeled as measured."
                )

            claim_label = str(result_provenance.get("claim_label", ""))
            if measurement_status in (
                "MOCKED",
                "ESTIMATED",
                PREPARED_NOT_EXECUTED
            ) and "MEASURED" in claim_label.upper():
                reasons.append(
                    "Estimated or mocked claim label contains MEASURED."
                )

        if execution_class in (MOCK_TEST, ESTIMATED_RESULT) and \
                measurement_status == MEASURED:
            reasons.append(
                "Mock or estimated execution cannot be marked as measured."
            )

        label_reasons = validate_execution_labels(manifest)
        checks["record_label_consistency"] = not label_reasons
        for label_reason in label_reasons:
            reasons.append(f"Record label conflict: {label_reason}")

        if execution_class == "CLOUD_EXECUTION" and \
                measurement_status == PREPARED_NOT_EXECUTED:
            result_keys = ("result", "results", "inference", "metrics")
            if any(key in manifest for key in result_keys):
                reasons.append(
                    "Prepared cloud experiment contains execution results."
                )

        dataset = provenance.get("dataset")
        if isinstance(dataset, dict):
            dataset_id = dataset.get("dataset_id")
            dataset_version = dataset.get("dataset_version")
            checks["dataset_present"] = (
                dataset_id not in (None, "", UNSPECIFIED)
                and dataset_version not in (None, "", UNSPECIFIED)
            )
            if not checks["dataset_present"]:
                reasons.append("Missing dataset identifier or version.")
        else:
            checks["dataset_present"] = False
            reasons.append("Missing dataset information.")

        model = provenance.get("model")
        if isinstance(model, dict):
            checks["model_present"] = bool(model.get("name")) and \
                bool(model.get("format")) and \
                model.get("format") != UNSPECIFIED
            if not checks["model_present"]:
                reasons.append("Missing model name or format.")
        else:
            checks["model_present"] = False
            reasons.append("Missing model information.")

        configuration = provenance.get("configuration")
        if isinstance(configuration, dict):
            expected_hash = hash_configuration(configuration)
            checks["configuration_hash_valid"] = (
                expected_hash == provenance.get("configuration_hash")
            )
            if not checks["configuration_hash_valid"]:
                reasons.append("Configuration hash mismatch.")
        else:
            checks["configuration_hash_valid"] = False
            reasons.append("Missing configuration.")

        can_compare = measurement_status in \
            COMPARABLE_MEASUREMENT_STATUSES

        return {
            "valid": not reasons,
            "can_compare": not reasons and can_compare,
            "reasons": reasons,
            "checks": checks,
            "original_metadata": deepcopy(manifest)
        }

    def validate_pair(self, baseline_record, optimized_record):
        baseline_validation = self.validate_manifest(baseline_record)
        optimized_validation = self.validate_manifest(optimized_record)
        reasons = []

        for label, validation in (
            ("baseline", baseline_validation),
            ("optimized", optimized_validation)
        ):
            for reason in validation["reasons"]:
                reasons.append(f"{label}: {reason}")

            if not validation["can_compare"]:
                reasons.append(
                    f"{label}: measurement status is not comparable."
                )

        checks = {
            "baseline_valid": baseline_validation["valid"],
            "optimized_valid": optimized_validation["valid"]
        }

        if reasons:
            return {
                "valid": False,
                "reasons": reasons,
                "checks": checks,
                "original_metadata": {
                    "baseline": deepcopy(baseline_record),
                    "optimized": deepcopy(optimized_record)
                }
            }

        baseline = baseline_record["provenance"]
        optimized = optimized_record["provenance"]

        execution_classes_match = (
            baseline["execution_class"] == optimized["execution_class"]
        )
        checks["execution_classes_match"] = execution_classes_match
        if not execution_classes_match:
            reasons.append(
                "Execution classes are incompatible."
            )

        statuses_match = (
            baseline["measurement_status"]
            == optimized["measurement_status"]
        )
        checks["measurement_statuses_match"] = statuses_match
        if not statuses_match:
            reasons.append("Measurement statuses are incompatible.")

        if baseline["execution_class"] == ESTIMATED_RESULT:
            reasons.append("Estimated results cannot be compared.")

        environment_match = baseline.get("environment") == \
            optimized.get("environment")
        checks["environment_match"] = environment_match
        if not environment_match:
            reasons.append("Execution environments are incompatible.")

        hardware_match = baseline.get("hardware_metadata") == \
            optimized.get("hardware_metadata")
        checks["hardware_match"] = hardware_match
        if not hardware_match:
            reasons.append("Hardware metadata is incompatible.")

        baseline_model = baseline.get("model", {})
        optimized_model = optimized.get("model", {})

        model_identity_match = (
            baseline_model.get("name") == optimized_model.get("name")
            and baseline_model.get("format") == optimized_model.get("format")
        )
        baseline_hash = baseline_model.get("hash")
        optimized_hash = optimized_model.get("hash")

        if baseline_hash is not None or optimized_hash is not None:
            model_identity_match = (
                model_identity_match
                and baseline_hash == optimized_hash
            )

        checks["model_identity_match"] = model_identity_match
        if not model_identity_match:
            reasons.append("Model identity mismatch.")

        baseline_dataset = baseline.get("dataset", {})
        optimized_dataset = optimized.get("dataset", {})
        dataset_match = (
            baseline_dataset == optimized_dataset
        )
        checks["dataset_match"] = dataset_match
        if not dataset_match:
            reasons.append("Dataset mismatch.")

        baseline_source = baseline.get(
            "result_provenance",
            {}
        ).get("source")
        optimized_source = optimized.get(
            "result_provenance",
            {}
        ).get("source")
        source_match = baseline_source == optimized_source
        checks["result_source_match"] = source_match
        if not source_match:
            reasons.append("Result sources are incompatible.")

        baseline_config = self._flatten(
            baseline.get("configuration", {})
        )
        optimized_config = self._flatten(
            optimized.get("configuration", {})
        )
        configuration_mismatches = []

        for key in set(baseline_config) | set(optimized_config):
            if baseline_config.get(key) == optimized_config.get(key):
                continue

            if key not in self.mutable_settings:
                configuration_mismatches.append(key)

        checks["configuration_mismatches"] = configuration_mismatches
        if configuration_mismatches:
            reasons.append(
                "Configuration mismatch: "
                + ", ".join(sorted(configuration_mismatches))
            )

        return {
            "valid": not reasons,
            "reasons": reasons,
            "checks": checks,
            "original_metadata": {
                "baseline": deepcopy(baseline_record),
                "optimized": deepcopy(optimized_record)
            }
        }

    def build_report(
        self,
        baseline_record,
        optimized_record,
        report_id=None
    ):
        validation = self.validate_pair(
            baseline_record,
            optimized_record
        )

        execution_class = None
        if validation["valid"]:
            execution_class = baseline_record["provenance"][
                "execution_class"
            ]

        if execution_class == MOCK_TEST:
            claim_label = "MOCK_TEST_COMPARISON"
        elif execution_class == "CLOUD_EXECUTION":
            claim_label = "CLOUD_EXECUTION_COMPARISON"
        elif validation["valid"]:
            claim_label = "MEASURED_LOCAL_COMPARISON"
        else:
            claim_label = "INVALID_COMPARISON"

        return {
            "schema_version": "1.0",
            "report_id": report_id or (
                "repro_"
                + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            ),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": (
                "REPRODUCIBILITY_VALID"
                if validation["valid"]
                else "REPRODUCIBILITY_INVALID"
            ),
            "success": validation["valid"],
            "execution_class": execution_class,
            "claim_label": claim_label,
            "validation": validation,
            "baseline_provenance": deepcopy(
                baseline_record.get("provenance")
                if isinstance(baseline_record, dict) else None
            ),
            "optimized_provenance": deepcopy(
                optimized_record.get("provenance")
                if isinstance(optimized_record, dict) else None
            ),
            "original_metadata": deepcopy(validation["original_metadata"]),
            "claim_limit": (
                "No performance or quality claim is permitted unless "
                "provenance is valid and measurement conditions match."
            ),
            "saved_path": None
        }

    def save_report(self, report, output_dir):
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)

        filename = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            + "_"
            + self._safe_name(report.get("report_id", "report"))
            + ".json"
        )
        path = output / filename

        report["saved_path"] = str(path)
        path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )

        return path
