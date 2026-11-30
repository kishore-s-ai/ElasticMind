from copy import deepcopy


COMMON_GENERATION_SETTINGS = {
    "context_size": 512,
    "max_tokens": 64,
    "temperature": 0.0,
    "seed": 42
}


def baseline_experiment_config():
    return {
        "name": "baseline_cpu",
        "backend": "CPU",
        "execution_class": "LOCAL_CPU_EXECUTION",
        "generation_settings": deepcopy(COMMON_GENERATION_SETTINGS),
        "runtime_settings": {
            "threads": 2,
            "n_gpu_layers": 0
        },
        "claim_label": "NOT_MEASURED"
    }


def optimized_experiment_config():
    return {
        "name": "optimized_cpu_candidate",
        "backend": "CPU",
        "execution_class": "LOCAL_CPU_EXECUTION",
        "generation_settings": deepcopy(COMMON_GENERATION_SETTINGS),
        "runtime_settings": {
            "threads": 4,
            "n_gpu_layers": 0
        },
        "claim_label": "NOT_MEASURED"
    }


def experiment_pair():
    return {
        "baseline": baseline_experiment_config(),
        "optimized": optimized_experiment_config()
    }


def validate_experiment_pair(pair):
    if not isinstance(pair, dict):
        return {
            "valid": False,
            "reasons": ["Experiment pair must be a dictionary."]
        }

    if "baseline" not in pair or "optimized" not in pair:
        return {
            "valid": False,
            "reasons": [
                "Experiment pair must include baseline and optimized."
            ]
        }

    baseline = pair["baseline"]
    optimized = pair["optimized"]
    reasons = []

    if baseline.get("generation_settings") != \
            optimized.get("generation_settings"):
        reasons.append(
            "Baseline and optimized generation settings are not identical."
        )

    if baseline.get("backend") != optimized.get("backend"):
        reasons.append("Backend settings are not identical.")

    if baseline.get("runtime_settings", {}).get("n_gpu_layers") != \
            optimized.get("runtime_settings", {}).get("n_gpu_layers"):
        reasons.append("GPU layer settings are not identical.")

    return {
        "valid": not reasons,
        "reasons": reasons,
        "baseline_name": baseline.get("name"),
        "optimized_name": optimized.get("name")
    }
