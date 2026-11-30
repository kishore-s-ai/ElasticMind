from engine.inference.preflight import InferencePreflight


class ModelCatalog:
    def __init__(self):
        self.candidates = {
            item["candidate_id"]: item
            for item in self._build_candidates()
        }

    @staticmethod
    def _build_candidates():
        source = "Hugging Face: bartowski/SmolLM2-360M-Instruct-GGUF"
        base_model = "HuggingFaceTB/SmolLM2-360M-Instruct"

        return [
            {
                "candidate_id": "smollm2_360m_q4_k_m",
                "display_name": "SmolLM2-360M-Instruct Q4_K_M",
                "source": source,
                "base_model": base_model,
                "license": "apache-2.0",
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "local_filename": (
                    "SmolLM2-360M-Instruct-Q4_K_M.gguf"
                ),
                "reported_size_gb": 0.27,
                "reported_size_source": (
                    "Public GGUF model card file table"
                ),
                "source_review_date": "2026-11-30",
                "llama_cpp_compatible": True,
                "recommended_for_first_run": True,
                "planning_kv_cache_gb": 0.05,
                "planning_runtime_overhead_gb": 0.15,
                "measured_quality_retention": None,
                "quality_estimate_source": "NOT MEASURED",
                "verification_status": (
                    "Source, license, quantization and reported size "
                    "reviewed. Local file hash not verified."
                )
            },
            {
                "candidate_id": "smollm2_360m_q5_k_m",
                "display_name": "SmolLM2-360M-Instruct Q5_K_M",
                "source": source,
                "base_model": base_model,
                "license": "apache-2.0",
                "format": "GGUF",
                "quantization": "Q5_K_M",
                "local_filename": (
                    "SmolLM2-360M-Instruct-Q5_K_M.gguf"
                ),
                "reported_size_gb": 0.29,
                "reported_size_source": (
                    "Public GGUF model card file table"
                ),
                "source_review_date": "2026-11-30",
                "llama_cpp_compatible": True,
                "recommended_for_first_run": False,
                "planning_kv_cache_gb": 0.05,
                "planning_runtime_overhead_gb": 0.15,
                "measured_quality_retention": None,
                "quality_estimate_source": "NOT MEASURED",
                "verification_status": (
                    "Source, license, quantization and reported size "
                    "reviewed. Local file hash not verified."
                )
            },
            {
                "candidate_id": "smollm2_360m_q2_k",
                "display_name": "SmolLM2-360M-Instruct Q2_K",
                "source": source,
                "base_model": base_model,
                "license": "apache-2.0",
                "format": "GGUF",
                "quantization": "Q2_K",
                "local_filename": (
                    "SmolLM2-360M-Instruct-Q2_K.gguf"
                ),
                "reported_size_gb": 0.219,
                "reported_size_source": (
                    "Public GGUF model card file table"
                ),
                "source_review_date": "2026-11-30",
                "llama_cpp_compatible": True,
                "recommended_for_first_run": False,
                "planning_kv_cache_gb": 0.05,
                "planning_runtime_overhead_gb": 0.15,
                "measured_quality_retention": None,
                "quality_estimate_source": "NOT MEASURED",
                "verification_status": (
                    "Source and size reviewed. Model card describes "
                    "significant quality loss; use only for comparison."
                )
            }
        ]

    def list_candidates(self, recommended_only=False):
        candidates = list(self.candidates.values())

        if recommended_only:
            candidates = [
                item for item in candidates
                if item["recommended_for_first_run"]
            ]

        return candidates

    def get_candidate(self, candidate_id):
        return self.candidates.get(candidate_id)

    def to_optimizer_configurations(self, candidate_ids=None):
        if candidate_ids is None:
            candidates = self.list_candidates()
        else:
            candidates = []
            for candidate_id in candidate_ids:
                candidate = self.get_candidate(candidate_id)
                if candidate is None:
                    raise ValueError(
                        f"Unknown candidate: {candidate_id}"
                    )
                candidates.append(candidate)

        configurations = []

        for candidate in candidates:
            configurations.append({
                "name": candidate["candidate_id"],
                "candidate_id": candidate["candidate_id"],
                "model_size_gb": candidate["reported_size_gb"],
                "kv_cache_gb": candidate["planning_kv_cache_gb"],
                "runtime_overhead_gb": (
                    candidate["planning_runtime_overhead_gb"]
                ),
                "quality_retention_estimate": 0,
                "measured_quality_retention": None,
                "quality_estimate_source": "NOT MEASURED"
            })

        return configurations

    def recommended_download(self):
        candidates = self.list_candidates(recommended_only=True)
        if not candidates:
            return None

        candidate = candidates[0]

        return {
            "candidate_id": candidate["candidate_id"],
            "filename": candidate["local_filename"],
            "source": candidate["source"],
            "license": candidate["license"],
            "quantization": candidate["quantization"],
            "reported_size_gb": candidate["reported_size_gb"]
        }

    def preflight_recommended_download(self, preflight=None):
        recommendation = self.recommended_download()
        if recommendation is None:
            return {
                "success": False,
                "reason": "No recommended candidate is available."
            }

        checker = preflight or InferencePreflight()

        result = checker.check(
            expected_download_gb=recommendation["reported_size_gb"]
        )

        return {
            "success": result["allowed"],
            "status": result["action"],
            "recommendation": recommendation,
            "preflight": result
        }
