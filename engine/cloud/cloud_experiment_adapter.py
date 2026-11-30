import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from engine.evaluation.execution_labels import (
    CLOUD_EXECUTION,
    ESTIMATED,
    ESTIMATED_RESULT,
    MEASUREMENT_STATUSES,
    PREPARED_NOT_EXECUTED,
    claim_label_for_status,
    measurement_labels_for_status
)
from engine.experiments.provenance import ExperimentProvenanceBuilder


PROJECT_ROOT = Path(__file__).resolve().parents[2]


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
        model_source_url=None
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
                "provider": self.provider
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
                "source_url": model_source_url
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
        if raw_status not in MEASUREMENT_STATUSES:
            raw_status = ESTIMATED

        manifest_provenance = (
            manifest.get("provenance", {})
            if isinstance(manifest, dict) else {}
        )

        result_configuration = dict(
            manifest_provenance.get("configuration", {})
        )
        result_configuration.update(
            raw_result.get("generation_settings", {})
            or manifest_provenance.get(
                "configuration",
                {}
            ).get("generation_settings", {})
        )

        model_path = raw_result.get("model_path")
        model_filename = raw_result.get("model_filename")

        if not model_filename and isinstance(model_path, str) \
                and model_path.strip():
            model_filename = Path(model_path).name

        model_name = (
            model_filename
            or manifest_provenance.get("model", {}).get("name")
            or "UNSPECIFIED"
        )

        result_provenance = self.provenance_builder.build(
            execution_class=CLOUD_EXECUTION,
            measurement_status=raw_status,
            result_source="supplied_cloud_result",
            model_name=model_name,
            model_path=model_path,
            model_format=manifest_provenance.get(
                "model",
                {}
            ).get("format"),
            configuration=result_configuration,
            environment=manifest_provenance.get(
                "environment",
                {"provider": self.provider, "executed": True}
            ),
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
                if isinstance(manifest, dict) else None
            }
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
            "status": "CLOUD_RESULT_NORMALIZED",
            "success": bool(raw_result.get("success", True)),
            "provider": self.provider,
            "execution_class": CLOUD_EXECUTION,
            "evidence_label": CLOUD_EXECUTION,
            "measurement_status": raw_status,
            "claim_label": claim_label_for_status(
                raw_status,
                CLOUD_EXECUTION
            ),
            "measurement_labels": measurement_labels_for_status(
                raw_status
            ),
            "not_local_laptop_performance": True,
            "model": {
                "path": raw_result.get("model_path"),
                "filename": raw_result.get("model_filename")
            },
            "prompt": prompt,
            "configuration": {
                "name": raw_result.get("config_name", "cloud_run"),
                "backend": raw_result.get("backend", "CLOUD"),
                "generation_settings": raw_result.get(
                    "generation_settings",
                    {}
                )
            },
            "inference": {
                "success": bool(raw_result.get("success", True)),
                "output": raw_result["output"],
                "elapsed_seconds": raw_result["elapsed_seconds"],
                "generated_tokens": raw_result["generated_tokens"],
                "tokens_per_second": raw_result["tokens_per_second"],
                "peak_sampled_process_ram_mb": raw_result.get(
                    "peak_sampled_process_ram_mb"
                ),
                "runtime": {
                    "measurement_type": "cloud_runtime_metrics",
                    "cpu_usage_percent_average": raw_result.get(
                        "cpu_usage_percent_average"
                    ),
                    "available_ram_gb_minimum": raw_result.get(
                        "available_ram_gb_minimum"
                    ),
                    "used_ram_gb_maximum": raw_result.get(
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
