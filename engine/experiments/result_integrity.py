from engine.evaluation.execution_labels import (
    BLOCKED,
    CLOUD_EXECUTION,
    ESTIMATED,
    ESTIMATED_RESULT,
    FAILED,
    MEASURED,
    MEASUREMENT_STATUSES,
    claim_label_for_status,
    measurement_labels_for_status,
    validate_execution_labels
)
from engine.experiments.provenance import hash_configuration
from engine.experiments.reproducibility import ReproducibilityValidator


REPORT_STATUS_PREPARED = "PREPARED"
REPORT_STATUS_EXECUTED = "EXECUTED"
REPORT_STATUS_VALIDATED = "VALIDATED"
REPORT_STATUS_INCOMPLETE = "INCOMPLETE"
REPORT_STATUS_FAILED = "FAILED"

REPORT_STATUSES = {
    REPORT_STATUS_PREPARED,
    REPORT_STATUS_EXECUTED,
    REPORT_STATUS_VALIDATED,
    REPORT_STATUS_INCOMPLETE,
    REPORT_STATUS_FAILED
}

REQUIRED_EXECUTION_METRICS = (
    "output",
    "elapsed_seconds",
    "prompt_tokens",
    "prompt_tokens_per_second",
    "generated_tokens",
    "generation_tokens_per_second",
    "tokens_per_second",
    "peak_sampled_process_ram_mb"
)


def _as_dict(value):
    return value if isinstance(value, dict) else {}


def _first_not_none(*values):
    for value in values:
        if value is not None:
            return value
    return None


def collect_reproducibility_metadata(manifest=None, result=None):
    manifest = _as_dict(manifest)
    result = _as_dict(result)
    manifest_provenance = _as_dict(manifest.get("provenance"))
    result_reproducibility = _as_dict(result.get("reproducibility"))
    result_model = _as_dict(result.get("model"))
    manifest_model = _as_dict(manifest.get("model"))
    provenance_model = _as_dict(manifest_provenance.get("model"))
    manifest_configuration = _as_dict(
        manifest_provenance.get("configuration")
    )
    embedded_manifest = _as_dict(result.get("original_manifest"))

    prompts = manifest.get("prompts")
    prompt = _first_not_none(
        result.get("prompt"),
        prompts[0] if isinstance(prompts, (list, tuple)) and prompts else None
    )

    generation_settings = _first_not_none(
        result.get("generation_settings"),
        result_reproducibility.get("generation_settings"),
        manifest.get("generation_settings"),
        manifest_configuration.get("generation_settings")
    )

    runtime_settings = _first_not_none(
        result.get("runtime_settings"),
        result_reproducibility.get("runtime_settings"),
        manifest.get("runtime_settings"),
        manifest_configuration.get("runtime_settings")
    )

    manifest_hash = hash_configuration(manifest) if manifest else None
    embedded_manifest_hash = (
        hash_configuration(embedded_manifest) if embedded_manifest else None
    )

    return {
        "manifest_link": {
            "manifest_id": manifest.get("manifest_id"),
            "manifest_hash": manifest_hash,
            "manifest_experiment_id": manifest_provenance.get("experiment_id"),
            "result_manifest_id": _first_not_none(
                result.get("manifest_id"),
                result_reproducibility.get("manifest_id"),
                embedded_manifest.get("manifest_id")
            ),
            "embedded_manifest_hash": embedded_manifest_hash,
            "embedded_in_result": bool(embedded_manifest)
        },
        "prompt": prompt,
        "generation_settings": generation_settings,
        "runtime_settings": runtime_settings,
        "configuration_hash": _first_not_none(
            manifest_provenance.get("configuration_hash"),
            result_reproducibility.get("configuration_hash")
        ),
        "model": {
            "filename": _first_not_none(
                result.get("model_filename"),
                result_reproducibility.get("model_filename"),
                result_model.get("filename"),
                manifest_model.get("filename"),
                provenance_model.get("name")
            ),
            "path": _first_not_none(
                result.get("model_path"),
                result_reproducibility.get("model_path"),
                result_model.get("path"),
                provenance_model.get("path")
            ),
            "sha256": _first_not_none(
                result.get("model_sha256"),
                result_reproducibility.get("model_sha256"),
                result_model.get("sha256"),
                result_model.get("hash"),
                manifest_model.get("sha256"),
                manifest_model.get("hash"),
                manifest.get("model_hash"),
                provenance_model.get("hash")
            ),
            "size_bytes": _first_not_none(
                result.get("model_size_bytes"),
                result_reproducibility.get("model_size_bytes"),
                result_model.get("size_bytes"),
                manifest_model.get("size_bytes"),
                manifest.get("model_size_bytes")
            ),
            "llama_cpp_version": _first_not_none(
                result.get("llama_cpp_version"),
                result_reproducibility.get("llama_cpp_version"),
                result_model.get("llama_cpp_version"),
                manifest_model.get("llama_cpp_version"),
                manifest.get("llama_cpp_version")
            )
        }
    }


def build_integrity_report(
    manifest=None,
    result=None,
    expected_execution_class=None,
    provider=None
):
    manifest = _as_dict(manifest)
    result = _as_dict(result)
    reproducibility = collect_reproducibility_metadata(manifest, result)
    manifest_link = reproducibility["manifest_link"]

    reasons = []
    checks = {}

    failed = (
        result.get("success") is False
        or result.get("measurement_status") == FAILED
        or result.get("measurement_status") == BLOCKED
        or result.get("error_type") is not None
    )
    executed = (
        result.get("success") is True
        and result.get("return_code", 0) == 0
        and not failed
    )

    checks["execution_success"] = executed
    checks["execution_failed"] = failed
    if failed:
        reasons.append("Inference failed or was blocked.")

    missing_measurements = [
        field
        for field in REQUIRED_EXECUTION_METRICS
        if field not in result or result.get(field) is None
    ]
    checks["missing_measurements"] = missing_measurements
    checks["measurements_complete"] = not missing_measurements
    if missing_measurements:
        reasons.append(
            "Missing measurements: " + ", ".join(missing_measurements) + "."
        )

    checks["manifest_present"] = bool(manifest)
    checks["manifest_id_present"] = bool(manifest_link["manifest_id"])
    if not manifest:
        reasons.append("Experiment manifest is missing.")
    elif not manifest_link["manifest_id"]:
        reasons.append("Experiment manifest id is missing.")

    if manifest_link["result_manifest_id"] is not None \
            and manifest_link["manifest_id"] is not None \
            and manifest_link["result_manifest_id"] \
            != manifest_link["manifest_id"]:
        checks["manifest_id_linked"] = False
        reasons.append("Result manifest id does not match the manifest.")
    else:
        checks["manifest_id_linked"] = (
            manifest_link["manifest_id"] is not None
            and manifest_link["result_manifest_id"]
            == manifest_link["manifest_id"]
        )

    if manifest_link["embedded_manifest_hash"] is not None \
            and manifest_link["manifest_hash"] is not None:
        checks["embedded_manifest_matches"] = (
            manifest_link["embedded_manifest_hash"]
            == manifest_link["manifest_hash"]
        )
        if not checks["embedded_manifest_matches"]:
            reasons.append("Embedded manifest does not match the manifest.")
    else:
        checks["embedded_manifest_matches"] = False

    if manifest:
        manifest_validation = ReproducibilityValidator().validate_manifest(
            manifest
        )
        checks["manifest_reproducibility_valid"] = bool(
            manifest_validation["valid"]
        )
        for reason in manifest_validation["reasons"]:
            reasons.append("Manifest validation: " + reason)
    else:
        checks["manifest_reproducibility_valid"] = False
        reasons.append("Manifest reproducibility validation was not possible.")

    model = reproducibility["model"]
    for field in ("filename", "sha256", "size_bytes", "llama_cpp_version"):
        checks[f"model_{field}_present"] = model[field] is not None
        if model[field] is None:
            reasons.append(f"Model {field} is missing.")

    checks["prompt_present"] = bool(reproducibility["prompt"])
    if not checks["prompt_present"]:
        reasons.append("Prompt is missing.")

    checks["generation_settings_present"] = bool(
        reproducibility["generation_settings"]
    )
    if not checks["generation_settings_present"]:
        reasons.append("Generation settings are missing.")

    execution_classes = []
    if manifest.get("execution_class") is not None:
        execution_classes.append(manifest.get("execution_class"))
    if result.get("execution_class") is not None:
        execution_classes.append(result.get("execution_class"))
    if expected_execution_class is not None:
        execution_classes.append(expected_execution_class)

    unique_classes = set(execution_classes)
    checks["execution_classes_consistent"] = len(unique_classes) <= 1
    if len(unique_classes) > 1:
        reasons.append("Execution classes conflict.")

    candidate_measurement_status = result.get("measurement_status")
    if candidate_measurement_status not in MEASUREMENT_STATUSES:
        candidate_measurement_status = FAILED if failed else ESTIMATED

    if result.get("execution_class") is not None \
            or result.get("evidence_label") is not None:
        label_candidate = {
            "execution_class": result.get("execution_class"),
            "evidence_label": result.get("evidence_label"),
            "measurement_status": candidate_measurement_status,
            "measurement_labels": result.get("measurement_labels"),
            "claim_label": result.get("claim_label"),
            "provenance": result.get("provenance")
        }
    elif expected_execution_class is not None:
        label_candidate = {
            "execution_class": expected_execution_class,
            "evidence_label": expected_execution_class,
            "measurement_status": candidate_measurement_status,
            "measurement_labels": result.get("measurement_labels"),
            "claim_label": result.get("claim_label"),
            "provenance": result.get("provenance")
        }
    elif manifest:
        label_candidate = manifest
    else:
        label_candidate = {
            "execution_class": ESTIMATED_RESULT,
            "evidence_label": ESTIMATED_RESULT,
            "measurement_status": candidate_measurement_status,
            "measurement_labels": result.get("measurement_labels"),
            "claim_label": result.get("claim_label"),
            "provenance": result.get("provenance")
        }

    label_errors = validate_execution_labels(label_candidate)

    checks["execution_labels_valid"] = not label_errors
    for error in label_errors:
        reasons.append("Execution label validation: " + error)

    if provider == "kaggle":
        checks["kaggle_cpu_separation"] = (
            expected_execution_class in (None, CLOUD_EXECUTION)
            and result.get("backend") in (None, "CPU")
        )
        if not checks["kaggle_cpu_separation"]:
            reasons.append("Kaggle CPU execution class or backend conflicts.")
    else:
        checks["kaggle_cpu_separation"] = True

    raw_measurement_status = result.get("measurement_status")
    if failed:
        effective_measurement_status = FAILED
    elif raw_measurement_status in MEASUREMENT_STATUSES:
        effective_measurement_status = raw_measurement_status
    else:
        effective_measurement_status = ESTIMATED

    invalid_labels = not checks["execution_labels_valid"] \
        or not checks["execution_classes_consistent"] \
        or not checks["kaggle_cpu_separation"]

    if failed or invalid_labels:
        report_status = REPORT_STATUS_FAILED
    elif not executed and not result:
        report_status = REPORT_STATUS_PREPARED
    elif not executed:
        report_status = REPORT_STATUS_INCOMPLETE
    elif missing_measurements:
        report_status = REPORT_STATUS_INCOMPLETE
    elif manifest and all(
        value is True
        for key, value in checks.items()
        if key not in {"missing_measurements", "execution_failed"}
    ):
        report_status = REPORT_STATUS_VALIDATED
    elif manifest:
        report_status = REPORT_STATUS_INCOMPLETE
    else:
        report_status = REPORT_STATUS_EXECUTED

    if report_status == REPORT_STATUS_FAILED:
        claim_label = claim_label_for_status(
            FAILED,
            expected_execution_class
        )
    elif report_status == REPORT_STATUS_INCOMPLETE \
            and effective_measurement_status == MEASURED:
        claim_label = "INCOMPLETE_RESULTS"
    else:
        claim_label = claim_label_for_status(
            effective_measurement_status,
            expected_execution_class
        )

    return {
        "schema_version": "1.0",
        "status": report_status,
        "execution_status": (
            REPORT_STATUS_FAILED if failed
            else REPORT_STATUS_EXECUTED if executed
            else REPORT_STATUS_PREPARED
        ),
        "validation_status": (
            report_status
            if report_status in {
                REPORT_STATUS_VALIDATED,
                REPORT_STATUS_INCOMPLETE,
                REPORT_STATUS_FAILED
            }
            else "NOT_VALIDATED"
        ),
        "is_completed_measured": bool(
            report_status == REPORT_STATUS_VALIDATED
            and effective_measurement_status == MEASURED
        ),
        "effective_measurement_status": effective_measurement_status,
        "claim_label": claim_label,
        "measurement_labels": (
            measurement_labels_for_status(FAILED)
            if report_status == REPORT_STATUS_FAILED
            else ["INCOMPLETE_RESULTS", "NOT_MEASURED"]
            if report_status == REPORT_STATUS_INCOMPLETE
            and effective_measurement_status == MEASURED
            else measurement_labels_for_status(effective_measurement_status)
        ),
        "execution_context": {
            "expected_execution_class": expected_execution_class,
            "manifest_execution_class": manifest.get("execution_class"),
            "result_execution_class": result.get("execution_class"),
            "provider": provider,
            "backend": result.get("backend"),
            "is_kaggle_cpu": bool(
                provider == "kaggle"
                and expected_execution_class == CLOUD_EXECUTION
                and _as_dict(result.get("runtime_settings")).get(
                    "n_gpu_layers"
                ) == 0
            )
        },
        "reproducibility": reproducibility,
        "separate_measurements": {
            "wall_clock_elapsed_seconds": result.get("elapsed_seconds"),
            "model_load_ms": result.get("model_load_ms"),
            "prompt_eval_ms": result.get("prompt_eval_ms"),
            "generation_ms": result.get("generation_ms"),
            "prompt_tokens_per_second": result.get(
                "prompt_tokens_per_second"
            ),
            "generation_tokens_per_second": result.get(
                "generation_tokens_per_second"
            ),
            "tokens_per_second_measurement": result.get(
                "tokens_per_second_measurement"
            ),
            "peak_sampled_process_ram_mb": result.get(
                "peak_sampled_process_ram_mb"
            )
        },
        "checks": checks,
        "reasons": reasons,
        "label_validation_errors": label_errors
    }
