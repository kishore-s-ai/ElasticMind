import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from engine.evaluation.execution_labels import (
    CLOUD_EXECUTION,
    ESTIMATED,
    ESTIMATED_RESULT,
    FAILED,
    MEASURED,
    MEASUREMENT_STATUSES,
    PREPARED_NOT_EXECUTED,
    claim_label_for_status,
    measurement_labels_for_status
)
from engine.experiments.provenance import ExperimentProvenanceBuilder
from engine.experiments.result_integrity import (
    REPORT_STATUS_EXECUTED,
    build_integrity_report,
    collect_reproducibility_metadata
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _first_not_none(*values):
    for value in values:
        if value is not None:
            return value
    return None


class CloudExperimentAdapter:
    SUPPORTED_PROVIDERS = {"colab", "kaggle"}

    def __init__(
        self,
        provider="colab",
        output_dir=None,
        provenance_builder=None,
        dataset_id="UNSPECIFIED",
        dataset_version="UNSPECIFIED"
    ):
        provider = str(provider).strip().lower()

        if provider not in self.SUPPORTED_PROVIDERS:
            raise ValueError(
                "provider must be either colab or kaggle."
            )

        self.provider = provider
        self.provenance_builder = (
            provenance_builder or ExperimentProvenanceBuilder()
        )
        self.dataset_id = dataset_id
        self.dataset_version = dataset_version
        self.output_dir = (
            Path(output_dir)
            if output_dir
            else PROJECT_ROOT / "experiments" / "cloud"
        )

    def create_notebook_setup_cell(self):
        if self.provider == "colab":
            return "\n".join([
                "!pip install --quiet llama-cpp-python",
                "SELECT_RUNTIME_MANUALLY = True",
                "EXECUTION_CLASS = 'CLOUD_EXECUTION'",
                "CLAIM_LIMIT = 'Cloud result is not local laptop performance.'"
            ])

        return "\n".join([
            "!pip install --quiet llama-cpp-python",
            "SELECT_ACCELERATOR_MANUALLY = True",
            "EXECUTION_CLASS = 'CLOUD_EXECUTION'",
            "CLAIM_LIMIT = 'Cloud result is not local laptop performance.'"
        ])

    def create_manifest(
        self,
        model_filename,
        prompts,
        generation_settings,
        runtime_settings=None,
        model_source_url=None,
        model_hash=None,
        model_size_bytes=None,
        llama_cpp_version=None
    ):
        if not isinstance(model_filename, str) or not model_filename.strip():
            raise ValueError("model_filename must be a non-empty string.")

        if isinstance(prompts, str) or not isinstance(prompts, (list, tuple)):
            raise ValueError("prompts must be a list of strings.")

        if not prompts:
            raise ValueError("prompts must contain at least one prompt.")

        for prompt in prompts:
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Each prompt must be a non-empty string.")

        if not isinstance(generation_settings, dict):
            raise ValueError("generation_settings must be a dictionary.")

        if runtime_settings is None:
            runtime_settings = {}

        if not isinstance(runtime_settings, dict):
            raise ValueError("runtime_settings must be a dictionary.")

        manifest_config = {
            "provider": self.provider,
            "generation_settings": dict(generation_settings),
            "runtime_settings": dict(runtime_settings)
        }

        provenance = self.provenance_builder.build(
            execution_class=CLOUD_EXECUTION,
            measurement_status=PREPARED_NOT_EXECUTED,
            result_source="cloud_manifest_preparation",
            model_name=model_filename.strip(),
            model_format=Path(model_filename).suffix or None,
            model_hash=model_hash,
            configuration=manifest_config,
            environment={
                "provider": self.provider,
                "execution_environment": "notebook",
                "executed": False
            },
            dataset_id=self.dataset_id,
            dataset_version=self.dataset_version,
            claim_label=ESTIMATED_RESULT,
            original_metadata={
                "manifest_kind": "cloud_preparation",
                "provider": self.provider,
                "model_size_bytes": model_size_bytes,
                "llama_cpp_version": llama_cpp_version
            }
        )

        return {
            "schema_version": "1.0",
            "manifest_id": (
                "cloud_"
                + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            ),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "provenance": provenance,
            "provider": self.provider,
            "execution_class": CLOUD_EXECUTION,
            "status": "PREPARED_NOT_EXECUTED",
            "claim_label": ESTIMATED_RESULT,
            "not_local_laptop_performance": True,
            "model": {
                "filename": model_filename.strip(),
                "source_url": model_source_url,
                "hash": model_hash,
                "size_bytes": model_size_bytes,
                "llama_cpp_version": llama_cpp_version
            },
            "prompts": list(prompts),
            "generation_settings": dict(generation_settings),
            "runtime_settings": dict(runtime_settings),
            "claim_limit": (
                "This manifest prepares a cloud experiment only. "
                "It is not evidence of local laptop inference."
            ),
            "setup_cell": self.create_notebook_setup_cell()
        }

    def normalize_result(self, raw_result, manifest=None):
        if not isinstance(raw_result, dict):
            raise ValueError("raw_result must be a dictionary.")

        failed_raw = (
            raw_result.get("success") is False
            or raw_result.get("measurement_status") == FAILED
            or raw_result.get("error_type") is not None
        )

        if not failed_raw:
            required_metrics = (
                "output",
                "elapsed_seconds",
                "generated_tokens",
                "tokens_per_second"
            )

            for metric_name in required_metrics:
                if metric_name not in raw_result:
                    raise ValueError(
                        f"raw_result is missing {metric_name}."
                    )

        prompt = raw_result.get("prompt")
        if manifest is not None:
            prompt = prompt or manifest.get("prompts", [None])[0]

        raw_status = raw_result.get("measurement_status")
        if failed_raw:
            raw_status = FAILED
        elif raw_status not in MEASUREMENT_STATUSES:
            raw_status = ESTIMATED

        manifest_provenance = (
            manifest.get("provenance", {})
            if isinstance(manifest, dict) else {}
        )
        manifest_configuration = (
            manifest_provenance.get("configuration", {})
            if isinstance(manifest_provenance.get("configuration"), dict)
            else {}
        )

        initial_reproducibility = collect_reproducibility_metadata(
            manifest,
            raw_result
        )

        result_configuration = dict(manifest_configuration)
        generation_settings = initial_reproducibility["generation_settings"]
        if generation_settings is None and isinstance(manifest, dict):
            generation_settings = manifest.get("generation_settings", {})
        if isinstance(generation_settings, dict):
            result_configuration.update(generation_settings)

        model_metadata = initial_reproducibility["model"]
        model_name = (
            model_metadata["filename"]
            or manifest_provenance.get("model", {}).get("name")
            or "UNSPECIFIED"
        )

        integrity_result = dict(raw_result)
        if isinstance(manifest, dict):
            integrity_result.setdefault(
                "manifest_id",
                manifest.get("manifest_id")
            )
            if "original_manifest" not in integrity_result:
                integrity_result["original_manifest"] = deepcopy(manifest)

        integrity = build_integrity_report(
            manifest=manifest,
            result=integrity_result,
            expected_execution_class=CLOUD_EXECUTION,
            provider=self.provider
        )
        reproducibility = integrity["reproducibility"]

        manifest_environment = manifest_provenance.get("environment")
        result_environment = (
            dict(manifest_environment)
            if isinstance(manifest_environment, dict) else {}
        )
        result_environment.setdefault("provider", self.provider)
        result_environment["executed"] = bool(
            raw_status == MEASURED
            and integrity.get("execution_status") == REPORT_STATUS_EXECUTED
        )

        result_provenance = self.provenance_builder.build(
            execution_class=CLOUD_EXECUTION,
            measurement_status=raw_status,
            result_source="supplied_cloud_result",
            model_name=model_name,
            model_path=model_metadata["path"],
            model_hash=model_metadata["sha256"],
            model_format=manifest_provenance.get(
                "model",
                {}
            ).get("format"),
            configuration=result_configuration,
            environment=result_environment,
            dataset_id=manifest_provenance.get(
                "dataset",
                {}
            ).get("dataset_id", self.dataset_id),
            dataset_version=manifest_provenance.get(
                "dataset",
                {}
            ).get("dataset_version", self.dataset_version),
            claim_label=claim_label_for_status(
                raw_status,
                CLOUD_EXECUTION
            ),
            original_metadata={
                "raw_result_keys": sorted(raw_result.keys()),
                "manifest_id": manifest.get("manifest_id")
                if isinstance(manifest, dict) else None,
                "manifest_hash": reproducibility["manifest_link"][
                    "manifest_hash"
                ],
                "model_size_bytes": model_metadata["size_bytes"],
                "llama_cpp_version": model_metadata["llama_cpp_version"]
            }
        )

        execution_success = (
            bool(raw_result.get("success", not failed_raw))
            and not failed_raw
        )

        raw_runtime = raw_result.get("runtime")
        if not isinstance(raw_runtime, dict):
            raw_runtime = {}

        def runtime_metric(name):
            return _first_not_none(
                raw_result.get(name),
                raw_runtime.get(name)
            )

        return {
            "schema_version": "1.0",
            "run_id": raw_result.get(
                "run_id",
                "cloud_" + datetime.now(timezone.utc).strftime(
                    "%Y%m%dT%H%M%S%fZ"
                )
            ),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "provenance": result_provenance,
            "original_manifest": deepcopy(manifest),
            "manifest_link": reproducibility["manifest_link"],
            "reproducibility": reproducibility,
            "integrity": integrity,
            "status": integrity["status"],
            "normalization_status": "CLOUD_RESULT_NORMALIZED",
            "success": execution_success,
            "provider": self.provider,
            "execution_class": CLOUD_EXECUTION,
            "evidence_label": CLOUD_EXECUTION,
            "measurement_status": raw_status,
            "claim_label": integrity["claim_label"],
            "measurement_labels": integrity["measurement_labels"],
            "not_local_laptop_performance": True,
            "model": {
                "path": model_metadata["path"],
                "filename": model_metadata["filename"],
                "sha256": model_metadata["sha256"],
                "size_bytes": model_metadata["size_bytes"],
                "llama_cpp_version": model_metadata["llama_cpp_version"]
            },
            "prompt": prompt,
            "configuration": {
                "name": raw_result.get("config_name", "cloud_run"),
                "backend": raw_result.get("backend", "CLOUD"),
                "generation_settings": (
                    reproducibility["generation_settings"] or {}
                ),
                "runtime_settings": (
                    reproducibility["runtime_settings"] or {}
                )
            },
            "inference": {
                "success": execution_success,
                "output": raw_result.get("output"),
                "elapsed_seconds": raw_result.get("elapsed_seconds"),
                "generated_tokens": raw_result.get("generated_tokens"),
                "tokens_per_second": raw_result.get("tokens_per_second"),
                "prompt_tokens": raw_result.get("prompt_tokens"),
                "prompt_tokens_per_second": raw_result.get(
                    "prompt_tokens_per_second"
                ),
                "generation_tokens": raw_result.get("generation_tokens"),
                "generation_tokens_per_second": raw_result.get(
                    "generation_tokens_per_second"
                ),
                "tokens_per_second_measurement": raw_result.get(
                    "tokens_per_second_measurement"
                ),
                "model_load_ms": raw_result.get("model_load_ms"),
                "peak_sampled_process_ram_mb": raw_result.get(
                    "peak_sampled_process_ram_mb"
                ),
                "runtime": {
                    "measurement_type": "cloud_runtime_metrics",
                    "cpu_usage_percent_average": runtime_metric(
                        "cpu_usage_percent_average"
                    ),
                    "available_ram_gb_minimum": runtime_metric(
                        "available_ram_gb_minimum"
                    ),
                    "used_ram_gb_maximum": runtime_metric(
                        "used_ram_gb_maximum"
                    )
                }
            },
            "claim_limit": (
                "Cloud execution result. Never present as local laptop "
                "CPU performance."
            )
        }

    def save_manifest(self, manifest):
        self.output_dir.mkdir(parents=True, exist_ok=True)

        filename = manifest.get("manifest_id", "cloud_manifest") + ".json"
        path = self.output_dir / filename

        path.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8"
        )

        return path
