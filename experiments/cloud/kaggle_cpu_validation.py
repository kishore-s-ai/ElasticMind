import json
import os
import shutil
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from engine.cloud.cloud_experiment_adapter import CloudExperimentAdapter
from engine.evaluation.execution_labels import (
    BLOCKED,
    CLOUD_EXECUTION,
    FAILED,
    claim_label_for_status,
    measurement_labels_for_status,
    validate_execution_labels
)
from engine.experiments.provenance import (
    ExperimentProvenanceBuilder,
    hash_configuration
)
from engine.experiments.result_integrity import (
    REPORT_STATUSES,
    REPORT_STATUS_FAILED,
    REPORT_STATUS_INCOMPLETE,
    REPORT_STATUS_VALIDATED,
    build_integrity_report
)
from engine.inference.baseline_engine import BaselineInferenceEngine
from engine.inference.preflight import InferencePreflight


DEFAULT_SOURCE_FILES = (
    Path("engine/evaluation/execution_labels.py"),
    Path("engine/cloud/cloud_experiment_adapter.py"),
    Path("engine/experiments/provenance.py"),
    Path("engine/experiments/result_integrity.py"),
    Path("engine/inference/baseline_engine.py"),
    Path("engine/inference/preflight.py"),
    Path("engine/inference/runtime_monitor.py"),
    Path("engine/models/model_analyzer.py"),
    Path("engine/models/model_catalog.py"),
)

DEFAULT_LLAMA_CLI_CANDIDATES = (
    Path("/kaggle/working/llama.cpp/build/bin/llama-cli"),
    Path("/kaggle/working/llama.cpp/llama-cli"),
    Path("/usr/local/bin/llama-cli"),
)

DEFAULT_MODEL_SEARCH_ROOTS = (
    Path("/kaggle/input"),
    Path("/kaggle/working/models"),
    Path("/kaggle/working"),
)

DEFAULT_GENERATION_SETTINGS = {
    "context_size": 512,
    "max_tokens": 64,
    "temperature": 0.0,
    "seed": 42,
}

DEFAULT_RUNTIME_SETTINGS = {
    "backend": "CPU",
    "threads": 2,
    "n_gpu_layers": 0,
}

DATASET_ID = "kaggle_cpu_validation"
DATASET_VERSION = "1.0"


class KaggleValidationError(RuntimeError):
    def __init__(self, stage, message, details=None):
        super().__init__(message)
        self.stage = stage
        self.message = message
        self.details = details or {}


class KaggleCpuValidationRunner:
    def __init__(
        self,
        project_root=None,
        model_path=None,
        llama_cli_path=None,
        prompt="What is the capital of France?",
        generation_settings=None,
        runtime_settings=None,
        output_dir=None,
        preflight=None,
        provenance_builder=None,
        adapter=None,
        engine_factory=None,
        runtime_monitor_factory=None,
        version_reader=None,
        source_files=None,
        llama_cli_candidates=None,
        model_search_roots=None
    ):
        self.project_root = Path(
            project_root or Path(__file__).resolve().parents[2]
        )
        self.model_path = (
            Path(model_path).expanduser() if model_path is not None else None
        )
        self.llama_cli_path = (
            Path(llama_cli_path).expanduser()
            if llama_cli_path is not None else None
        )
        self.prompt = prompt

        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty string.")

        self.generation_settings = dict(
            generation_settings or DEFAULT_GENERATION_SETTINGS
        )
        self.runtime_settings = dict(
            runtime_settings or DEFAULT_RUNTIME_SETTINGS
        )
        self.output_dir = (
            Path(output_dir).expanduser()
            if output_dir
            else self.project_root / "experiments" / "cloud" / "reports"
        )
        self.preflight = preflight or InferencePreflight(
            root_path=self.project_root
        )
        self.provenance_builder = (
            provenance_builder or ExperimentProvenanceBuilder()
        )
        self.adapter = adapter or CloudExperimentAdapter(
            provider="kaggle",
            output_dir=self.output_dir,
            dataset_id=DATASET_ID,
            dataset_version=DATASET_VERSION
        )
        self.engine_factory = engine_factory
        self.runtime_monitor_factory = runtime_monitor_factory
        self.version_reader = (
            version_reader or BaselineInferenceEngine._read_llama_cpp_version
        )
        self.source_files = tuple(
            Path(item)
            for item in (
                source_files
                if source_files is not None
                else DEFAULT_SOURCE_FILES
            )
        )
        self.llama_cli_candidates = tuple(
            Path(item)
            for item in (
                llama_cli_candidates
                if llama_cli_candidates is not None
                else DEFAULT_LLAMA_CLI_CANDIDATES
            )
        )
        self.model_search_roots = tuple(
            Path(item)
            for item in (
                model_search_roots
                if model_search_roots is not None
                else DEFAULT_MODEL_SEARCH_ROOTS
            )
        )

    def verify_source_files(self):
        missing = []
        checked = []

        for relative_path in self.source_files:
            path = (
                relative_path
                if relative_path.is_absolute()
                else self.project_root / relative_path
            )
            checked.append(str(path))
            if not path.is_file():
                missing.append(str(path))

        verification = {
            "status": "VERIFIED" if not missing else "FAILED",
            "project_root": str(self.project_root),
            "checked_files": checked,
            "missing_files": missing
        }

        if missing:
            raise KaggleValidationError(
                "source_verification",
                "Required ElasticMind source files are missing: "
                + ", ".join(missing),
                {"verification": verification}
            )

        return verification

    def discover_llama_cli(self):
        candidates = []

        if self.llama_cli_path is not None:
            candidates.append(self.llama_cli_path)

        candidates.extend(self.llama_cli_candidates)

        which_path = shutil.which("llama-cli")
        if which_path:
            candidates.append(Path(which_path))

        checked = []
        seen = set()

        for candidate in candidates:
            path = Path(candidate).expanduser()
            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            checked.append(key)

            if path.is_file() and os.access(str(path), os.X_OK):
                return path, {
                    "status": "DISCOVERED",
                    "path": str(path),
                    "checked_candidates": checked
                }

        raise KaggleValidationError(
            "llama_cli_discovery",
            "No existing executable llama-cli was found.",
            {"checked_candidates": checked}
        )

    def discover_model(self):
        if self.model_path is not None:
            self._validate_model_file(self.model_path)
            return self.model_path

        found = []
        seen = set()

        for root in self.model_search_roots:
            root_path = Path(root).expanduser()
            if not root_path.exists():
                continue

            for path in root_path.rglob("*.gguf"):
                if not path.is_file():
                    continue
                key = str(path.resolve())
                if key in seen:
                    continue
                seen.add(key)
                found.append(path)

        if len(found) == 1:
            self._validate_model_file(found[0])
            return found[0]

        if len(found) > 1:
            raise KaggleValidationError(
                "model_discovery",
                "Multiple GGUF models were found; specify model_path.",
                {"candidates": sorted(str(path) for path in found)}
            )

        raise KaggleValidationError(
            "model_discovery",
            "No existing .gguf model was found. Automatic downloads are disabled.",
            {"search_roots": [str(root) for root in self.model_search_roots]}
        )

    def _validate_model_file(self, path):
        model_path = Path(path).expanduser()

        if not model_path.is_file():
            raise KaggleValidationError(
                "model_validation",
                f"Model file was not found: {model_path}"
            )

        if model_path.suffix.lower() != ".gguf":
            raise KaggleValidationError(
                "model_validation",
                f"Model file is not a .gguf file: {model_path}"
            )

        return model_path

    def _validate_generation_settings(self):
        settings = dict(self.generation_settings)
        context_size = settings.get("context_size")
        max_tokens = settings.get("max_tokens")
        temperature = settings.get("temperature")
        seed = settings.get("seed")

        if (
            isinstance(context_size, bool)
            or not isinstance(context_size, int)
            or context_size < 128
        ):
            raise KaggleValidationError(
                "configuration_validation",
                "context_size must be an integer >= 128."
            )

        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < 1
        ):
            raise KaggleValidationError(
                "configuration_validation",
                "max_tokens must be a positive integer."
            )

        if temperature is not None and (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or temperature < 0
        ):
            raise KaggleValidationError(
                "configuration_validation",
                "temperature must be a non-negative number."
            )

        if seed is not None and (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or seed < 0
        ):
            raise KaggleValidationError(
                "configuration_validation",
                "seed must be a non-negative integer."
            )

        return {
            "context_size": context_size,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed
        }

    def _validate_runtime_settings(self):
        settings = dict(self.runtime_settings)
        backend = str(settings.get("backend", "")).strip().upper()
        threads = settings.get("threads")
        n_gpu_layers = settings.get("n_gpu_layers")

        if backend != "CPU":
            raise KaggleValidationError(
                "configuration_validation",
                "Kaggle CPU validation requires backend=CPU."
            )

        if (
            isinstance(threads, bool)
            or not isinstance(threads, int)
            or threads < 1
        ):
            raise KaggleValidationError(
                "configuration_validation",
                "threads must be a positive integer."
            )

        if (
            isinstance(n_gpu_layers, bool)
            or not isinstance(n_gpu_layers, int)
            or n_gpu_layers != 0
        ):
            raise KaggleValidationError(
                "configuration_validation",
                "GPU offload is disabled; n_gpu_layers must be 0."
            )

        return {
            "backend": "CPU",
            "threads": threads,
            "n_gpu_layers": 0
        }

    def _calculate_model_metadata(self, model_path):
        try:
            size_bytes = model_path.stat().st_size
        except OSError as error:
            raise KaggleValidationError(
                "model_metadata",
                f"Unable to inspect model file size: {error}"
            )

        if size_bytes <= 0:
            raise KaggleValidationError(
                "model_metadata",
                "Model file is empty."
            )

        sha256 = self.provenance_builder.compute_model_hash(model_path)
        if not isinstance(sha256, str) or not sha256.strip():
            raise KaggleValidationError(
                "model_metadata",
                "Model SHA-256 could not be calculated."
            )

        return size_bytes, sha256.strip()

    def _record_llama_cpp_version(self, executable):
        version = self.version_reader(str(executable))

        if not isinstance(version, str) or not version.strip():
            raise KaggleValidationError(
                "llama_cpp_version",
                "llama.cpp version could not be recorded."
            )

        return version.strip()

    def _run_preflight(self, model_path):
        preflight_report = self.preflight.check(
            model_path=str(model_path),
            expected_download_gb=0.0
        )

        if not isinstance(preflight_report, dict):
            raise KaggleValidationError(
                "preflight",
                "Inference preflight did not return a dictionary."
            )

        if not preflight_report.get("allowed") \
                or preflight_report.get("action") != "ALLOW_INFERENCE":
            reasons = preflight_report.get("reasons") or [
                "Inference preflight blocked execution."
            ]
            raise KaggleValidationError(
                "preflight",
                "Inference preflight blocked execution: " + "; ".join(
                    str(reason) for reason in reasons
                ),
                {"preflight": preflight_report}
            )

        return preflight_report

    def prepare(self):
        source_verification = self.verify_source_files()
        executable, executable_info = self.discover_llama_cli()
        model_path = self.discover_model()
        model_size_bytes, model_sha256 = self._calculate_model_metadata(
            model_path
        )
        llama_cpp_version = self._record_llama_cpp_version(executable)
        preflight_report = self._run_preflight(model_path)
        generation_settings = self._validate_generation_settings()
        runtime_settings = self._validate_runtime_settings()

        manifest = self.adapter.create_manifest(
            model_filename=model_path.name,
            prompts=[self.prompt],
            generation_settings=generation_settings,
            runtime_settings=runtime_settings,
            model_source_url=None,
            model_hash=model_sha256,
            model_size_bytes=model_size_bytes,
            llama_cpp_version=llama_cpp_version
        )

        manifest_path = self.adapter.save_manifest(manifest)

        if manifest.get("status") != "PREPARED_NOT_EXECUTED":
            raise KaggleValidationError(
                "manifest_validation",
                "Manifest must be saved as PREPARED_NOT_EXECUTED."
            )

        return {
            "project_root": str(self.project_root),
            "source_verification": source_verification,
            "executable": executable_info,
            "llama_cpp_version": llama_cpp_version,
            "model": {
                "path": str(model_path),
                "filename": model_path.name,
                "size_bytes": model_size_bytes,
                "sha256": model_sha256,
                "source": "existing_file_only"
            },
            "preflight": preflight_report,
            "generation_settings": generation_settings,
            "runtime_settings": runtime_settings,
            "manifest": manifest,
            "manifest_path": str(manifest_path)
        }

    def _execute_inference(self, context):
        if self.engine_factory is not None:
            engine = self.engine_factory(
                model_path=context["model"]["path"],
                llama_cli_path=context["executable"]["path"],
                llama_cpp_version=context["llama_cpp_version"],
                runtime_monitor_factory=self.runtime_monitor_factory
            )
        else:
            engine = BaselineInferenceEngine(
                model_path=context["model"]["path"],
                llama_cli_path=context["executable"]["path"],
                llama_cpp_version=context["llama_cpp_version"],
                runtime_monitor_factory=self.runtime_monitor_factory
            )

        raw_result = engine.run(
            prompt=self.prompt,
            context_size=context["generation_settings"]["context_size"],
            max_tokens=context["generation_settings"]["max_tokens"],
            threads=context["runtime_settings"]["threads"],
            temperature=context["generation_settings"]["temperature"],
            seed=context["generation_settings"]["seed"],
            n_gpu_layers=0
        )

        if not isinstance(raw_result, dict):
            raise KaggleValidationError(
                "execution",
                "Inference engine did not return a dictionary."
            )

        return raw_result

    def _prepare_raw_result(self, context, raw_result):
        prepared = dict(raw_result)
        manifest = context["manifest"]

        prepared.setdefault("prompt", self.prompt)
        prepared.setdefault("config_name", "kaggle_cpu_baseline")
        prepared.setdefault("backend", "CPU")
        prepared.setdefault("manifest_id", manifest.get("manifest_id"))
        prepared.setdefault("original_manifest", deepcopy(manifest))
        prepared.setdefault(
            "generation_settings",
            dict(context["generation_settings"])
        )
        prepared.setdefault(
            "runtime_settings",
            dict(context["runtime_settings"])
        )
        prepared.setdefault("model_path", context["model"]["path"])
        prepared.setdefault("model_filename", context["model"]["filename"])
        prepared.setdefault("model_sha256", context["model"]["sha256"])
        prepared.setdefault(
            "model_size_bytes",
            context["model"]["size_bytes"]
        )
        prepared.setdefault(
            "llama_cpp_version",
            context["llama_cpp_version"]
        )

        return prepared

    def _normalize_result(self, context, raw_result):
        prepared = self._prepare_raw_result(context, raw_result)
        normalized = self.adapter.normalize_result(
            prepared,
            manifest=context["manifest"]
        )

        if not isinstance(normalized, dict):
            raise KaggleValidationError(
                "normalization",
                "CloudExperimentAdapter did not return a dictionary."
            )

        return normalized

    def _runner_checks(self, context, normalized):
        manifest = context["manifest"]
        link = normalized.get("manifest_link") or {}
        expected_hash = hash_configuration(manifest)

        checks = {
            "execution_class_is_cloud": (
                normalized.get("execution_class") == CLOUD_EXECUTION
                and normalized.get("evidence_label") == CLOUD_EXECUTION
            ),
            "not_local_laptop_performance": (
                normalized.get("not_local_laptop_performance") is True
            ),
            "execution_labels_valid": (
                validate_execution_labels(normalized) == []
            ),
            "manifest_id_matches": (
                link.get("manifest_id") == manifest.get("manifest_id")
            ),
            "result_manifest_id_matches": (
                link.get("result_manifest_id")
                == manifest.get("manifest_id")
            ),
            "manifest_hash_matches": (
                link.get("manifest_hash") == expected_hash
            ),
            "embedded_manifest_hash_matches": (
                link.get("embedded_manifest_hash") == expected_hash
            ),
            "embedded_manifest_in_result": (
                link.get("embedded_in_result") is True
            ),
            "runtime_backend_cpu": (
                context["runtime_settings"].get("backend") == "CPU"
            ),
            "gpu_offload_disabled": (
                context["runtime_settings"].get("n_gpu_layers") == 0
            )
        }

        return checks

    def _failed_check_names(self, checks):
        return sorted(
            name for name, passed in checks.items() if passed is not True
        )

    def _build_success_report(self, context, normalized):
        checks = self._runner_checks(context, normalized)
        failed_checks = self._failed_check_names(checks)
        integrity_report = deepcopy(
            normalized.get("integrity")
            or build_integrity_report(
                manifest=context["manifest"],
                result=normalized,
                expected_execution_class=CLOUD_EXECUTION,
                provider="kaggle"
            )
        )

        runner_reasons = [
            "Runner check failed: " + name for name in failed_checks
        ]

        status = integrity_report.get("status")
        if status not in REPORT_STATUSES:
            status = REPORT_STATUS_FAILED
            runner_reasons.append("Integrity report status is invalid.")

        if not runner_reasons \
                and status == REPORT_STATUS_VALIDATED \
                and not integrity_report.get("is_completed_measured"):
            status = REPORT_STATUS_INCOMPLETE
            runner_reasons.append(
                "Integrity was validated without a completed MEASURED result."
            )

        if runner_reasons:
            status = REPORT_STATUS_FAILED
            integrity_report["status"] = REPORT_STATUS_FAILED
            integrity_report["validation_status"] = REPORT_STATUS_FAILED
            integrity_report["is_completed_measured"] = False
            integrity_report.setdefault("reasons", []).extend(runner_reasons)
            integrity_report["claim_label"] = claim_label_for_status(
                FAILED,
                CLOUD_EXECUTION
            )
            integrity_report["measurement_labels"] = (
                measurement_labels_for_status(FAILED)
            )

        success = bool(
            normalized.get("success")
            and status == REPORT_STATUS_VALIDATED
        )

        if status == REPORT_STATUS_FAILED:
            claim_label = claim_label_for_status(FAILED, CLOUD_EXECUTION)
            measurement_status = FAILED
            measurement_labels = measurement_labels_for_status(FAILED)
        else:
            claim_label = normalized.get(
                "claim_label",
                integrity_report.get("claim_label")
            )
            measurement_status = normalized.get("measurement_status")
            measurement_labels = normalized.get("measurement_labels")

        return {
            "schema_version": "1.0",
            "report_id": (
                "kaggle_cpu_validation_"
                + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            ),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "provider": "kaggle",
            "execution_class": CLOUD_EXECUTION,
            "evidence_label": CLOUD_EXECUTION,
            "measurement_status": measurement_status,
            "claim_label": claim_label,
            "measurement_labels": measurement_labels,
            "not_local_laptop_performance": True,
            "status": status,
            "success": success,
            "claim_limit": (
                "Kaggle cloud CPU result. Never present this as local "
                "laptop performance."
            ),
            "source_verification": context["source_verification"],
            "executable": context["executable"],
            "model": context["model"],
            "llama_cpp_version": context["llama_cpp_version"],
            "preflight": context["preflight"],
            "generation_settings": context["generation_settings"],
            "runtime_settings": context["runtime_settings"],
            "manifest_id": context["manifest"].get("manifest_id"),
            "manifest_path": context["manifest_path"],
            "manifest_hash": hash_configuration(context["manifest"]),
            "manifest_link": normalized.get("manifest_link"),
            "reproducibility": normalized.get("reproducibility"),
            "runner_checks": checks,
            "runner_reasons": runner_reasons,
            "integrity": integrity_report,
            "measurements": (
                integrity_report.get("separate_measurements")
                or normalized.get("inference", {})
            ),
            "normalized_result": normalized,
            "saved_path": None
        }

    def _build_failure_report(self, error, context):
        if isinstance(error, KaggleValidationError):
            stage = error.stage
            message = error.message
            details = error.details
        else:
            stage = "execution"
            message = str(error)
            details = {"error_type": type(error).__name__}

        measurement_status = (
            BLOCKED if stage == "preflight" else FAILED
        )
        manifest = context.get("manifest") if context else None
        failure_result = {
            "success": False,
            "error_type": details.get(
                "error_type",
                "KaggleValidationError"
            ),
            "measurement_status": measurement_status,
            "backend": "CPU",
            "runtime_settings": (
                context.get("runtime_settings")
                if context else {"n_gpu_layers": 0}
            )
        }

        if isinstance(manifest, dict):
            failure_result["manifest_id"] = manifest.get("manifest_id")
            failure_result["original_manifest"] = deepcopy(manifest)

        integrity_report = build_integrity_report(
            manifest=manifest,
            result=failure_result,
            expected_execution_class=CLOUD_EXECUTION,
            provider="kaggle"
        )

        return {
            "schema_version": "1.0",
            "report_id": (
                "kaggle_cpu_validation_failed_"
                + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            ),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "provider": "kaggle",
            "execution_class": CLOUD_EXECUTION,
            "evidence_label": CLOUD_EXECUTION,
            "measurement_status": measurement_status,
            "claim_label": claim_label_for_status(
                measurement_status,
                CLOUD_EXECUTION
            ),
            "measurement_labels": measurement_labels_for_status(
                measurement_status
            ),
            "not_local_laptop_performance": True,
            "status": REPORT_STATUS_FAILED,
            "success": False,
            "claim_limit": (
                "Kaggle cloud CPU result. Never present this as local "
                "laptop performance."
            ),
            "failure": {
                "stage": stage,
                "message": message,
                "details": details
            },
            "source_verification": (
                context.get("source_verification") if context else None
            ),
            "executable": context.get("executable") if context else None,
            "model": context.get("model") if context else None,
            "llama_cpp_version": (
                context.get("llama_cpp_version") if context else None
            ),
            "preflight": context.get("preflight") if context else None,
            "manifest_id": (
                manifest.get("manifest_id")
                if isinstance(manifest, dict) else None
            ),
            "manifest_path": (
                context.get("manifest_path") if context else None
            ),
            "runner_checks": {},
            "runner_reasons": [message],
            "integrity": integrity_report,
            "measurements": integrity_report.get(
                "separate_measurements"
            ),
            "saved_path": None
        }

    def _save_report(self, report):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        report_id = report.get(
            "report_id",
            "kaggle_cpu_validation_"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        )
        path = self.output_dir / f"{report_id}.json"
        report["saved_path"] = str(path)
        path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8"
        )
        return report

    def run(self):
        context = None

        try:
            context = self.prepare()
            raw_result = self._execute_inference(context)
            normalized = self._normalize_result(context, raw_result)
            report = self._build_success_report(context, normalized)
        except Exception as error:
            if isinstance(error, KaggleValidationError):
                failure = error
            else:
                failure = KaggleValidationError(
                    "execution",
                    str(error),
                    {"error_type": type(error).__name__}
                )
            report = self._build_failure_report(failure, context)

        return self._save_report(report)


def run_kaggle_cpu_validation(**kwargs):
    return KaggleCpuValidationRunner(**kwargs).run()
