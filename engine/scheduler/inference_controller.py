import os
from datetime import datetime, timezone
from pathlib import Path

from engine.evaluation.execution_labels import (
    BLOCKED,
    CLOUD_EXECUTION,
    ESTIMATED_RESULT,
    FAILED,
    LOCAL_CPU_EXECUTION,
    MEASURED,
    MOCKED,
    MOCK_TEST,
    PREPARED_NOT_EXECUTED,
    claim_label_for_status,
    make_execution_context,
    resolve_execution_class
)
from engine.evaluation.quality_budget import QualityBudgetController
from engine.experiments.provenance import (
    UNSPECIFIED,
    ExperimentProvenanceBuilder
)
from engine.inference.baseline_engine import BaselineInferenceEngine
from engine.inference.preflight import InferencePreflight
from engine.memory.memory_manager import DynamicMemoryManager
from engine.scheduler.execution_scheduler import AdaptiveExecutionScheduler


class AdaptiveInferenceController:

    def __init__(
        self,
        quality_controller=None,
        memory_manager=None,
        execution_scheduler=None,
        inference_engine_factory=None,
        evidence_label=None,
        preflight=None,
        provenance_builder=None,
        dataset_id=UNSPECIFIED,
        dataset_version=UNSPECIFIED
    ):
        self.quality_controller = (
            quality_controller or QualityBudgetController()
        )

        self.memory_manager = (
            memory_manager or DynamicMemoryManager()
        )

        self.execution_scheduler = (
            execution_scheduler or AdaptiveExecutionScheduler()
        )

        if inference_engine_factory is None:
            self.inference_engine_factory = BaselineInferenceEngine
            self.evidence_label = evidence_label or "REAL_EXECUTION"
        else:
            self.inference_engine_factory = inference_engine_factory
            self.evidence_label = (
                evidence_label or "INJECTED_ENGINE_NOT_CLASSIFIED"
            )

        resolved_class = resolve_execution_class(
            {"evidence_label": self.evidence_label}
        )

        if resolved_class is None:
            resolved_class = (
                LOCAL_CPU_EXECUTION
                if inference_engine_factory is None
                else MOCK_TEST
            )

        if resolved_class == CLOUD_EXECUTION:
            raise ValueError(
                "AdaptiveInferenceController is local-only."
            )

        if inference_engine_factory is not None \
                and resolved_class == LOCAL_CPU_EXECUTION:
            raise ValueError(
                "An injected engine cannot be labeled as real local "
                "execution."
            )

        self.execution_class = resolved_class
        self.preflight = preflight or InferencePreflight()
        self.provenance_builder = (
            provenance_builder or ExperimentProvenanceBuilder()
        )
        self.dataset_id = dataset_id
        self.dataset_version = dataset_version

    def start_inference(
        self,
        task_id,
        configurations,
        minimum_quality_retention=90
    ):
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("Task ID must be a non-empty string.")

        task_id = task_id.strip()

        selection = self.quality_controller.select(
            configurations,
            minimum_quality_retention
        )

        if selection["selected_configuration"] is None:
            return {
                "success": False,
                "task_id": task_id,
                "reason": selection["status"],
                "selected_configuration": None
            }

        selected = selection["selected_configuration"]

        memory_snapshot = self.memory_manager.get_memory_snapshot()

        memory_request = self.memory_manager.allocate(
            task_name=task_id,
            memory_gb=selected["estimated_required_memory_gb"]
        )

        if not memory_request["success"]:
            return {
                "success": False,
                "task_id": task_id,
                "reason": memory_request["reason"],
                "selected_configuration": selected["name"],
                "memory_allocation": memory_request
            }

        estimated_required_memory_gb = memory_request.get(
            "allocated_gb",
            selected["estimated_required_memory_gb"]
        )

        execution_plan = self.execution_scheduler.create_execution_plan(
            logical_cores=os.cpu_count() or 1,
            available_memory_gb=memory_snapshot["available_ram_gb"],
            estimated_required_memory_gb=estimated_required_memory_gb
        )

        if not execution_plan["success"]:
            release_result = self.finish_inference(task_id)

            return {
                "success": False,
                "task_id": task_id,
                "reason": execution_plan["reason"],
                "selected_configuration": selected["name"],
                "execution_plan": execution_plan,
                "memory_allocation": memory_request,
                "memory_release": release_result
            }

        return {
            "success": True,
            "task_id": task_id,
            "selected_configuration": selected["name"],
            "estimated_memory_gb": (
                selected["estimated_required_memory_gb"]
            ),
            "quality_estimate": (
                selected["quality_retention_estimate"]
            ),
            "execution_plan": execution_plan,
            "memory_allocation": memory_request,
            "status": "INFERENCE CONFIGURATION APPROVED",
            "estimate_only": True
        }

    def _build_provenance(
        self,
        run_id,
        model_path,
        prompt,
        context,
        decision,
        preflight_result,
        error_type=None,
        error_message=None,
        inference=None
    ):
        if context["measurement_status"] == BLOCKED:
            result_source = "inference_controller_preflight"
        elif self.execution_class == LOCAL_CPU_EXECUTION:
            result_source = "inference_controller_real_engine"
        else:
            result_source = "inference_controller_injected_engine"

        decision = decision or {}
        execution_plan = decision.get("execution_plan")
        generation_settings = decision.get("generation_settings", {})

        configuration = {
            "task_id": decision.get("task_id"),
            "selected_configuration": decision.get(
                "selected_configuration"
            ),
            "generation_settings": generation_settings,
            "runtime_settings": decision.get("runtime_settings", {}),
            "execution_plan": execution_plan
        }

        original_metadata = {
            "run_id": run_id,
            "task_id": decision.get("task_id"),
            "model_path": str(model_path),
            "prompt": prompt,
            "preflight_status": preflight_result.get("status"),
            "preflight_action": preflight_result.get("action"),
            "error_type": error_type,
            "error_message": error_message,
            "inference_present": isinstance(inference, dict)
        }

        return self.provenance_builder.build(
            execution_class=context["execution_class"],
            measurement_status=context["measurement_status"],
            result_source=result_source,
            model_name=Path(model_path).name or str(model_path),
            model_format=Path(model_path).suffix or None,
            model_path=model_path,
            configuration=configuration,
            environment={
                "backend": "CPU",
                "runner": "inference_controller",
                "evidence_label": self.evidence_label
            },
            dataset_id=self.dataset_id,
            dataset_version=self.dataset_version,
            claim_label=context["claim_label"],
            original_metadata=original_metadata
        )

    def execute_inference(
        self,
        task_id,
        configurations,
        model_path,
        prompt,
        context_size=512,
        max_tokens=64,
        threads=4,
        minimum_quality_retention=90,
        temperature=None,
        seed=None,
        generation_settings=None
    ):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")

        if not isinstance(context_size, int) or context_size < 128:
            raise ValueError("Context size must be an integer >= 128.")

        if not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer.")

        if not isinstance(threads, int) or threads < 1:
            raise ValueError("threads must be a positive integer.")

        if generation_settings is None:
            generation_settings = {}

        if not isinstance(generation_settings, dict):
            raise ValueError("generation_settings must be a dictionary.")

        generation_settings = dict(generation_settings)
        generation_settings.setdefault("context_size", context_size)
        generation_settings.setdefault("max_tokens", max_tokens)

        if temperature is not None:
            generation_settings["temperature"] = temperature

        if seed is not None:
            generation_settings["seed"] = seed

        context_size = generation_settings["context_size"]
        max_tokens = generation_settings["max_tokens"]
        temperature = generation_settings.get("temperature")
        seed = generation_settings.get("seed")

        created_at = datetime.now(timezone.utc)
        run_id = (
            "ctl_"
            + created_at.strftime("%Y%m%dT%H%M%S%fZ")
            + "_"
            + str(task_id).strip().replace(" ", "_")[:40]
        )

        preflight_result = self.preflight.check(model_path=Path(model_path))

        result = {
            "schema_version": "1.0",
            "run_id": run_id,
            "created_at_utc": created_at.isoformat(),
            "success": False,
            "task_id": task_id,
            "selected_configuration": None,
            "quality_estimate": None,
            "model_path": str(model_path),
            "prompt": prompt,
            "preflight": preflight_result,
            "system_memory_before": preflight_result.get("memory"),
            "system_memory_after": None,
            "execution_plan": None,
            "memory_allocation": None,
            "memory_release": None,
            "inference": None,
            "error_type": None,
            "error_message": None,
            "status": "INFERENCE_NOT_STARTED",
            "execution_class": ESTIMATED_RESULT,
            "evidence_label": "PREPARED_NOT_EXECUTED",
            "measurement_status": PREPARED_NOT_EXECUTED,
            "claim_label": claim_label_for_status(
                PREPARED_NOT_EXECUTED,
                ESTIMATED_RESULT
            ),
            "measurement_labels": [],
            "provenance": None
        }

        decision_context = {
            "task_id": task_id,
            "generation_settings": generation_settings,
            "runtime_settings": {
                "threads": threads,
                "n_gpu_layers": 0
            }
        }

        def apply_context(context):
            result["execution_class"] = context["execution_class"]
            result["evidence_label"] = context["evidence_label"]
            result["measurement_status"] = context["measurement_status"]
            result["claim_label"] = context["claim_label"]
            result["measurement_labels"] = context["measurement_labels"]
            result["provenance"] = self._build_provenance(
                run_id,
                model_path,
                prompt,
                context,
                decision_context,
                preflight_result,
                error_type=result.get("error_type"),
                error_message=result.get("error_message"),
                inference=result.get("inference")
            )

        initial_context = make_execution_context(
            "PREPARED_NOT_EXECUTED",
            PREPARED_NOT_EXECUTED,
            ESTIMATED_RESULT
        )
        apply_context(initial_context)

        if not preflight_result.get("allowed"):
            blocked_context = make_execution_context(
                "BLOCKED_BY_PREFLIGHT",
                BLOCKED,
                ESTIMATED_RESULT
            )
            result["status"] = "BLOCKED_BY_PREFLIGHT"
            result["reason"] = "; ".join(
                preflight_result.get("reasons", [])
            )
            apply_context(blocked_context)
            return result

        decision = self.start_inference(
            task_id,
            configurations,
            minimum_quality_retention
        )

        result["selected_configuration"] = decision.get(
            "selected_configuration"
        )
        result["quality_estimate"] = decision.get("quality_estimate")
        result["execution_plan"] = decision.get("execution_plan")
        result["memory_allocation"] = decision.get("memory_allocation")
        result["memory_release"] = decision.get("memory_release")
        decision_context["selected_configuration"] = decision.get(
            "selected_configuration"
        )
        decision_context["execution_plan"] = decision.get("execution_plan")

        if not decision["success"]:
            result["status"] = "INFERENCE_NOT_STARTED"
            result["reason"] = decision.get("reason")
            apply_context(initial_context)
            return result

        plan = decision.get("execution_plan") or {}
        if plan.get("gpu_offload"):
            failure_context = make_execution_context(
                self.evidence_label,
                FAILED,
                self.execution_class
            )
            result["status"] = "UNSUPPORTED_EXECUTION_PLAN"
            result["reason"] = "GPU offload is not supported."
            apply_context(failure_context)
            return result

        if plan.get("cpu_threads") is not None:
            threads = plan["cpu_threads"]

        decision_context["runtime_settings"] = {
            "threads": threads,
            "n_gpu_layers": 0
        }

        inference_success = False
        status = "INFERENCE_FAILED"
        error_type = None
        error_message = None

        try:
            engine = self.inference_engine_factory(model_path)

            inference_result = engine.run(
                prompt=prompt,
                context_size=context_size,
                max_tokens=max_tokens,
                threads=threads,
                temperature=temperature,
                seed=seed,
                n_gpu_layers=0
            )

            result["inference"] = inference_result

            if isinstance(inference_result, dict) and \
                    inference_result.get("success") is True:
                inference_success = True
                status = "INFERENCE_COMPLETED"
            else:
                status = "INFERENCE_FAILED_INVALID_RESULT"

        except TimeoutError as error:
            status = "TIMEOUT"
            error_type = type(error).__name__
            error_message = str(error)

        except Exception as error:
            status = "INFERENCE_FAILED"
            error_type = type(error).__name__
            error_message = str(error)

        finally:
            result["system_memory_after"] = (
                self.preflight.get_memory_snapshot()
            )
            if result["memory_release"] is None:
                result["memory_release"] = self.finish_inference(task_id)

        memory_released = (
            isinstance(result["memory_release"], dict)
            and result["memory_release"].get("success") is True
        )

        if inference_success and memory_released:
            final_status = MEASURED if self.execution_class == \
                LOCAL_CPU_EXECUTION else MOCKED
            final_context = make_execution_context(
                self.evidence_label,
                final_status,
                self.execution_class
            )
        else:
            final_context = make_execution_context(
                self.evidence_label,
                FAILED,
                self.execution_class
            )

            if inference_success and not memory_released:
                status = "INFERENCE_COMPLETED_MEMORY_RELEASE_FAILED"

        result["success"] = inference_success and memory_released
        result["status"] = status
        result["error_type"] = error_type
        result["error_message"] = error_message

        apply_context(final_context)

        return result

    def finish_inference(self, task_id):
        result = self.memory_manager.release(task_id)

        return {
            "success": result["success"],
            "task_id": task_id,
            "release_result": result,
            "status": (
                "TASK FINISHED"
                if result["success"]
                else "TASK NOT FOUND"
            )
        }


if __name__ == "__main__":

    controller = AdaptiveInferenceController()

    configurations = [
        {
            "name": "Compact Profile",
            "model_size_gb": 0.10,
            "kv_cache_gb": 0.05,
            "runtime_overhead_gb": 0.10,
            "quality_retention_estimate": 85
        },
        {
            "name": "Balanced Profile",
            "model_size_gb": 0.15,
            "kv_cache_gb": 0.05,
            "runtime_overhead_gb": 0.10,
            "quality_retention_estimate": 92
        },
        {
            "name": "High Quality Profile",
            "model_size_gb": 0.30,
            "kv_cache_gb": 0.10,
            "runtime_overhead_gb": 0.20,
            "quality_retention_estimate": 96
        }
    ]

    print("\n========== ELASTICMIND ==========")
    print("    INTEGRATED INFERENCE CONTROLLER")
    print("=================================")

    result = controller.start_inference(
        task_id="inference_task_001",
        configurations=configurations,
        minimum_quality_retention=90
    )

    print("\nINFERENCE DECISION:")
    print(result)

    if result["success"]:
        print("\nFINISHING INFERENCE TASK:")
        print(controller.finish_inference("inference_task_001"))

    print("\nController execution completed.")
    print("Note: This creates an execution plan; it does not run an LLM.")
