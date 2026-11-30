from copy import deepcopy

from engine.pareto.analysis import (
    build_measured_dataset,
    extract_metrics,
    filter_feasible,
    select_pareto_configuration
)
from engine.workload.selector import select_configurations


ABLATIONS = (
    "static_high_quality",
    "static_low_resource",
    "fixed_threads_2",
    "fixed_threads_4",
    "no_workload_awareness",
    "no_quality_budget",
    "no_pareto",
    "full_waqb_pi"
)

DEFAULT_CONFIGURATIONS = (
    {
        "name": "ctx256_t2_o64",
        "context_size": 256,
        "max_tokens": 64,
        "threads": 2,
        "generation_settings": {
            "temperature": 0.0,
            "seed": 42
        },
        "runtime_settings": {
            "n_gpu_layers": 0
        }
    },
    {
        "name": "ctx512_t2_o96",
        "context_size": 512,
        "max_tokens": 96,
        "threads": 2,
        "generation_settings": {
            "temperature": 0.0,
            "seed": 42
        },
        "runtime_settings": {
            "n_gpu_layers": 0
        }
    },
    {
        "name": "ctx512_t4_o96",
        "context_size": 512,
        "max_tokens": 96,
        "threads": 4,
        "generation_settings": {
            "temperature": 0.0,
            "seed": 42
        },
        "runtime_settings": {
            "n_gpu_layers": 0
        }
    },
    {
        "name": "ctx768_t4_o128",
        "context_size": 768,
        "max_tokens": 128,
        "threads": 4,
        "generation_settings": {
            "temperature": 0.0,
            "seed": 42
        },
        "runtime_settings": {
            "n_gpu_layers": 0
        }
    },
    {
        "name": "ctx1024_t8_o160",
        "context_size": 1024,
        "max_tokens": 160,
        "threads": 8,
        "generation_settings": {
            "temperature": 0.0,
            "seed": 42
        },
        "runtime_settings": {
            "n_gpu_layers": 0
        }
    }
)


class WaqbConfigurationError(ValueError):
    pass


def default_configurations():
    return deepcopy(list(DEFAULT_CONFIGURATIONS))


def validate_configuration(configuration):
    if not isinstance(configuration, dict):
        return ["Configuration must be a dictionary."]

    reasons = []
    name = configuration.get("name")
    if not isinstance(name, str) or not name.strip():
        reasons.append("Configuration name must be a non-empty string.")

    for field, minimum in (("context_size", 128), ("max_tokens", 1),
                           ("threads", 1)):
        value = configuration.get(field)
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < minimum
        ):
            reasons.append(
                f"Configuration {field} must be an integer >= {minimum}."
            )

    generation = configuration.get("generation_settings")
    if not isinstance(generation, dict):
        reasons.append("generation_settings must be a dictionary.")

    runtime = configuration.get("runtime_settings")
    if not isinstance(runtime, dict):
        reasons.append("runtime_settings must be a dictionary.")
    elif runtime.get("n_gpu_layers", 0) != 0:
        reasons.append("WAQB-PI is CPU-only; n_gpu_layers must be 0.")

    return reasons


def configuration_by_name(configurations, name):
    for configuration in configurations:
        if configuration.get("name") == name:
            return configuration
    return None


def _measured_records(records, names=None, workload_class=None):
    accepted, _ = build_measured_dataset(records or [])

    if names is not None:
        accepted = [
            record
            for record in accepted
            if extract_metrics(record)["config_id"] in names
        ]

    if workload_class:
        accepted = [
            record
            for record in accepted
            if extract_metrics(record)["workload_class"] == workload_class
        ]

    return accepted


def _config_from_record(configurations, record):
    if record is None:
        return None
    return configuration_by_name(
        configurations,
        extract_metrics(record)["config_id"]
    )


def _policy_result(configuration, basis):
    return {
        "configuration": deepcopy(configuration) if configuration else None,
        "selection_basis": basis
    }


def select_ablation_configuration(
    ablation,
    workload,
    configurations=None,
    calibration_records=None,
    quality_floor=None,
    max_latency_ms=None,
    max_memory_mb=None
):
    if ablation not in ABLATIONS:
        raise WaqbConfigurationError(f"Unknown ablation: {ablation}")

    configurations = (
        deepcopy(configurations)
        if configurations is not None
        else default_configurations()
    )

    if not configurations:
        raise WaqbConfigurationError("No configurations were supplied.")

    for configuration in configurations:
        reasons = validate_configuration(configuration)
        if reasons:
            raise WaqbConfigurationError("; ".join(reasons))

    workload_candidates = select_configurations(workload, configurations)

    if not workload_candidates:
        workload_candidates = list(configurations)

    names = {item["name"] for item in workload_candidates}

    if ablation == "static_high_quality":
        selected = max(
            configurations,
            key=lambda item: (
                item["context_size"],
                item["max_tokens"],
                item["threads"],
                item["name"]
            )
        )
        return _policy_result(selected, "STATIC_MAX_RESOURCE")

    if ablation == "static_low_resource":
        selected = min(
            workload_candidates,
            key=lambda item: (
                item["context_size"],
                item["max_tokens"],
                item["threads"],
                item["name"]
            )
        )
        return _policy_result(selected, "STATIC_MIN_WORKLOAD_FEASIBLE")

    if ablation in ("fixed_threads_2", "fixed_threads_4"):
        threads = 2 if ablation == "fixed_threads_2" else 4
        fixed = [
            item for item in workload_candidates
            if item["threads"] == threads
        ]
        if fixed:
            return _policy_result(fixed[0], "FIXED_THREAD_COUNT")
        fallback = min(
            workload_candidates,
            key=lambda item: (abs(item["threads"] - threads), item["name"])
        )
        return _policy_result(fallback, "FIXED_THREAD_FALLBACK")

    measured = _measured_records(
        calibration_records,
        names=names,
        workload_class=(
            workload.get("task_class")
            if isinstance(workload, dict)
            else None
        )
    )

    if ablation == "no_workload_awareness":
        all_measured = _measured_records(calibration_records)
        selected = _config_from_record(
            configurations,
            select_pareto_configuration(all_measured)
        )
        if selected:
            return _policy_result(selected, "MEASURED_PARETO_NO_WORKLOAD")
        fallback = configurations[len(configurations) // 2]
        return _policy_result(fallback, "ESTIMATED_FALLBACK_NO_WORKLOAD")

    if ablation == "no_quality_budget":
        selected = _config_from_record(
            configurations,
            select_pareto_configuration(measured)
        )
        if selected:
            return _policy_result(selected, "MEASURED_PARETO_NO_BUDGET")
        return _policy_result(
            workload_candidates[0],
            "ESTIMATED_FALLBACK_NO_BUDGET"
        )

    if ablation == "no_pareto":
        feasible = filter_feasible(
            measured,
            quality_floor=quality_floor,
            max_latency_ms=max_latency_ms,
            max_memory_mb=max_memory_mb
        )
        if feasible:
            ranked = sorted(
                feasible,
                key=lambda record: (
                    -extract_metrics(record)["quality"],
                    extract_metrics(record)["latency_ms"],
                    extract_metrics(record)["memory_mb"]
                )
            )
            selected = _config_from_record(configurations, ranked[0])
            if selected:
                return _policy_result(selected, "MEASURED_QUALITY_NO_PARETO")
        return _policy_result(
            workload_candidates[0],
            "ESTIMATED_FALLBACK_NO_PARETO"
        )

    selected = _config_from_record(
        configurations,
        select_pareto_configuration(
            measured,
            quality_floor=quality_floor,
            max_latency_ms=max_latency_ms,
            max_memory_mb=max_memory_mb
        )
    )
    if selected:
        return _policy_result(selected, "MEASURED_PARETO_FULL")

    return _policy_result(
        workload_candidates[0],
        "ESTIMATED_FALLBACK_FULL"
    )
