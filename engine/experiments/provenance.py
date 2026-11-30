import hashlib
import json
import platform
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import psutil

from engine.evaluation.execution_labels import (
    ESTIMATED,
    ESTIMATED_RESULT,
    EXECUTION_CLASSES,
    MEASURED,
    MEASUREMENT_STATUSES,
    MOCKED,
    MOCK_TEST,
    PREPARED_NOT_EXECUTED
)


UNSPECIFIED = "UNSPECIFIED"


def hash_configuration(configuration):
    payload = json.dumps(
        configuration,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def collect_static_hardware_metadata():
    return {
        "operating_system": platform.system(),
        "os_version": platform.version(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True)
    }


def collect_runtime_metadata():
    return {
        "python_version": platform.python_version(),
        "psutil_version": psutil.__version__
    }


class ExperimentProvenanceBuilder:
    def _require_text(self, value, name):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string.")
        return value.strip()

    def compute_model_hash(self, model_path):
        path = Path(model_path)

        if not path.is_file():
            return None

        digest = hashlib.sha256()

        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)

        return digest.hexdigest()

    def detect_model_format(self, model_path, model_format=None):
        if model_format:
            return self._require_text(model_format, "model_format").upper()

        if model_path is None:
            return UNSPECIFIED

        try:
            suffix = Path(model_path).suffix
        except (TypeError, ValueError):
            return UNSPECIFIED

        if suffix:
            return suffix.lstrip(".").upper()

        return UNSPECIFIED

    def build(
        self,
        execution_class,
        measurement_status,
        result_source,
        model_name,
        model_format=None,
        model_path=None,
        model_hash=None,
        configuration=None,
        environment=None,
        runtime_metadata=None,
        dataset_id=None,
        dataset_version=None,
        claim_label=None,
        original_metadata=None
    ):
        if execution_class not in EXECUTION_CLASSES:
            raise ValueError("Invalid execution_class.")

        if measurement_status not in MEASUREMENT_STATUSES:
            raise ValueError("Invalid measurement_status.")

        result_source = self._require_text(result_source, "result_source")
        model_name = self._require_text(model_name, "model_name")

        if configuration is None:
            configuration = {}

        if not isinstance(configuration, dict):
            raise ValueError("configuration must be a dictionary.")

        if environment is None:
            environment = {}

        if not isinstance(environment, dict):
            raise ValueError("environment must be a dictionary.")

        if runtime_metadata is None:
            runtime_metadata = collect_runtime_metadata()

        if not isinstance(runtime_metadata, dict):
            raise ValueError("runtime_metadata must be a dictionary.")

        resolved_dataset_id = (
            dataset_id.strip()
            if isinstance(dataset_id, str) and dataset_id.strip()
            else UNSPECIFIED
        )
        resolved_dataset_version = (
            dataset_version.strip()
            if isinstance(dataset_version, str) and dataset_version.strip()
            else UNSPECIFIED
        )

        if claim_label is None:
            if measurement_status in (MOCKED, ESTIMATED,
                                      PREPARED_NOT_EXECUTED):
                claim_label = ESTIMATED_RESULT
            else:
                claim_label = execution_class

        resolved_model_hash = model_hash
        if resolved_model_hash is None and model_path is not None:
            resolved_model_hash = self.compute_model_hash(model_path)

        configuration = deepcopy(configuration)
        environment = deepcopy(environment)
        runtime_metadata = deepcopy(runtime_metadata)

        preserved = deepcopy(original_metadata or {})
        preserved.update({
            "execution_class": execution_class,
            "measurement_status": measurement_status,
            "result_source": result_source,
            "model_name": model_name,
            "dataset_id": resolved_dataset_id,
            "dataset_version": resolved_dataset_version
        })

        return {
            "schema_version": "1.0",
            "experiment_id": "exp_" + uuid.uuid4().hex,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "execution_class": execution_class,
            "execution_label": execution_class,
            "measurement_status": measurement_status,
            "result_provenance": {
                "source": result_source,
                "claim_label": claim_label,
                "is_measured": measurement_status == MEASURED,
                "is_mock_or_estimated": measurement_status in (
                    MOCKED,
                    ESTIMATED,
                    PREPARED_NOT_EXECUTED
                ),
                "is_prepared_only": (
                    measurement_status == PREPARED_NOT_EXECUTED
                )
            },
            "model": {
                "name": model_name,
                "format": self.detect_model_format(
                    model_path,
                    model_format
                ),
                "path": str(model_path) if model_path is not None else None,
                "hash": resolved_model_hash,
                "hash_status": (
                    "available" if resolved_model_hash else "unavailable"
                )
            },
            "configuration": configuration,
            "configuration_hash": hash_configuration(configuration),
            "environment": environment,
            "hardware_metadata": collect_static_hardware_metadata(),
            "runtime_metadata": runtime_metadata,
            "dataset": {
                "dataset_id": resolved_dataset_id,
                "dataset_version": resolved_dataset_version
            },
            "original_metadata": preserved
        }
