# ElasticMind — Full Architecture Integration Audit V2

Audit date: 2026-11-30  
Project root: `C:\Users\ELCOT\Documents\ElasticMind`  
Scope: after Steps 1–6  
Audit type: read-only source inspection + safe tests + read-only gate checks  
Only file created by this audit: `docs\ELASTICMIND_ARCHITECTURE_AUDIT_V2.md`

## Top-line verdict

ElasticMind is a **partially integrated research codebase**, not an end-to-end working LLM experiment system.

- Planning, feasibility, memory accounting, scheduling, unit-tested inference wrappers, provenance generation, reproducibility validation, and cloud manifest preparation exist.
- The intended full chain is **not connected end to end**.
- No real GGUF model is present.
- Real local inference was **not executed**.
- Cloud jobs were **not executed**.
- Current safety gate result is **BLOCKED_BY_HARDWARE**.
- Final status: **BLOCKED — REAL LLM INFERENCE NOT EXECUTED**.

Passing unit tests prove unit behavior only. They do **not** prove end-to-end architecture integration.

## Classification definitions

| Classification | Meaning used in this audit |
|---|---|
| `VERIFIED_INTEGRATION` | A direct source call path exists between the two stages and the produced object is consumed by the next stage. |
| `IMPLEMENTED_NOT_INTEGRATED` | Both modules exist, but the intended transition is not wired or the output is not consumed correctly. |
| `MOCK_ONLY` | The transition is demonstrated with injected/stub objects only. |
| `ESTIMATED_ONLY` | The transition works on assumptions/heuristics, not measured execution or measured quality. |
| `BLOCKED_BY_HARDWARE` | Code exists, but real execution cannot be verified under current RAM/model conditions. |
| `MISSING` | No implementation or call path exists. |

## Read-only checks performed

### 1. Preflight gate

Command:

```powershell
python -m engine.inference.preflight
```

Observed result:

```text
status: BLOCKED
allowed: false
action: BLOCK_INFERENCE
reason: Available RAM is below the 2.0 GB target.
total_ram_gb: 7.239
available_ram_gb: 0.872
used_percent: 88.0
required_available_ram_gb: 2.0
safety_reserve_gb: 0.5
usable_after_reserve_gb: 0.372
free_gb: 11.37
```

### 2. Model catalog download gate

Command:

```powershell
python -c "import json; from engine.models.model_catalog import ModelCatalog; print(json.dumps(ModelCatalog().preflight_recommended_download(), indent=2))"
```

Observed result:

```text
success: false
status: BLOCK_MODEL_DOWNLOAD
candidate_id: smollm2_360m_q4_k_m
filename: SmolLM2-360M-Instruct-Q4_K_M.gguf
reported_size_gb: 0.27
reason: Available RAM is below the 2.0 GB target.
```

### 3. Full unit suite

Command:

```powershell
python -m unittest discover -s tests -v
```

Observed result:

```text
Ran 117 tests in 0.250s
OK
```

This result is preserved as evidence of unit-level correctness only.

### 4. Safe label/provenance probe

A temporary-directory mock-engine probe was used. No real model, no real inference, no cloud job.

Observed output:

```text
{
  "evidence_label": "MOCK_TEST",
  "execution_class": "LOCAL_CPU_EXECUTION",
  "resolved_class": "LOCAL_CPU_EXECUTION",
  "measurement_status": "MOCKED",
  "claim_label": "ESTIMATED_RESULT"
}
```

This confirms an execution-label contradiction described in section 6.

## Module inspection summary

| Area | Main file(s) | Implemented role | Integration status |
|---|---|---|---|
| Hardware detection | `engine\hardware\analyzer.py` | CPU, RAM, GPU name, disk snapshot | Implemented, but not consumed by pipeline modules |
| Model analysis | `engine\models\model_analyzer.py` | File/format/size scan and rough memory heuristic | Implemented, only used by audit script |
| Model catalog | `engine\models\model_catalog.py` | Candidate metadata, optimizer config mapping, download preflight | Implemented, not connected to controller/benchmark |
| Resource feasibility | `engine\optimizer\feasibility.py` | RAM budget and estimated requirement | Integrated into optimizer |
| Configuration optimizer | `engine\optimizer\configuration_optimizer.py` | Selects feasible/highest estimated quality config | Integrated into quality budget and controller |
| Quality budget | `engine\evaluation\quality_budget.py` | Filters configs by estimated quality retention | Integrated into controller |
| Memory manager | `engine\memory\memory_manager.py` | Logical RAM commitments, release, overcommit checks | Integrated into controller; not physical reservation |
| Execution scheduler | `engine\scheduler\execution_scheduler.py` | CPU-only execution plan | Integrated into controller planning |
| Inference controller | `engine\scheduler\inference_controller.py` | Planning + optional engine execution | Partially integrated; no preflight/provenance/final report |
| Baseline engine | `engine\inference\baseline_engine.py` | llama.cpp CLI wrapper, output/timing/RSS parsing | Implemented; real run blocked |
| Runtime monitoring | `engine\inference\runtime_monitor.py` | System CPU/RAM sampling | Integrated into baseline engine |
| Preflight | `engine\inference\preflight.py` | 2 GB RAM and disk/model safety gate | Integrated into benchmark runner only |
| Benchmark runner | `engine\inference\benchmark_runner.py` | Single/paired gated runs, JSON records | Integrated for records; depends on fake engine in tests |
| Experiment comparison | `engine\inference\experiment_comparison.py` | Metric comparison + reproducibility validation | Integrated into paired benchmark reports |
| Cloud adapter | `engine\cloud\cloud_experiment_adapter.py` | Prepared Colab/Kaggle manifests and result normalization | Implemented but disconnected from main pipeline |
| Provenance | `engine\experiments\provenance.py` | IDs, hashes, hardware/runtime/dataset metadata | Integrated into benchmark/cloud records |
| Reproducibility | `engine\experiments\reproducibility.py` | Manifest/pair validation and report builder | Validator integrated into comparator; report builder not integrated |
| Response evaluator | `engine\evaluation\response_evaluator.py` | Dataset scoring and retention comparison | Implemented but disconnected from benchmark/controller |
| Dashboard/report consumer | `dashboard\` | Empty | Missing |

## Architecture integration matrix

Intended chain:

`Hardware analysis → Feasibility assessment → Configuration selection → Quality-budget validation → Memory allocation → Execution scheduling → Inference engine → Runtime metric collection → Quality evaluation → Benchmark comparison → Provenance validation → Final experiment report`

| # | Transition | Classification | Source evidence | Audit finding |
|---:|---|---|---|---|
| 1 | Hardware analysis → Feasibility assessment | `IMPLEMENTED_NOT_INTEGRATED` | `HardwareAnalyzer` exists; `ResourceFeasibilityEngine.get_memory_budget()` calls `psutil` directly. | No production call from `HardwareAnalyzer` into feasibility. Hardware analysis is duplicated, not chained. |
| 2 | Feasibility assessment → Configuration selection | `ESTIMATED_ONLY` | `AdaptiveConfigurationOptimizer.optimize()` calls `ResourceFeasibilityEngine.evaluate()`. | Real wiring exists, but requirements and quality values are estimates. `ModelCatalog.to_optimizer_configurations()` is not called by the pipeline. |
| 3 | Configuration selection → Quality-budget validation | `ESTIMATED_ONLY` | `QualityBudgetController.select()` calls `optimizer.optimize()`. | Filtering uses `quality_retention_estimate`; measured quality is `None` in catalog configs. |
| 4 | Quality-budget validation → Memory allocation | `VERIFIED_INTEGRATION` | `AdaptiveInferenceController.start_inference()` selects config, snapshots memory, then calls `memory_manager.allocate()`. | Call path exists. Allocation is logical only, not OS-level RAM reservation. |
| 5 | Memory allocation → Execution scheduling | `IMPLEMENTED_NOT_INTEGRATED` | Controller calls `create_execution_plan()` before `allocate()`. | Intended order is reversed. Scheduler consumes a memory snapshot, not the allocation result. |
| 6 | Execution scheduling → Inference engine | `IMPLEMENTED_NOT_INTEGRATED` | `execute_inference()` calls engine factory directly; `start_inference()` plan output is not passed to the engine. | `cpu_threads` in the plan is not consumed. Benchmark runner also bypasses scheduler and uses config `threads` directly. |
| 7 | Inference engine → Runtime metric collection | `BLOCKED_BY_HARDWARE` | `BaselineInferenceEngine` instantiates `SystemRuntimeMonitor` and samples process RSS. | Code wiring exists, but no real GGUF/runnable inference exists. Tests use stub runtime metrics only. |
| 8 | Runtime metric collection → Quality evaluation | `MISSING` | `QualityEvaluator` is imported only by tests and `evidence\audit_demonstrations.py`. | No production path from inference responses to dataset evaluation. |
| 9 | Quality evaluation → Benchmark comparison | `MISSING` | `ExperimentComparator` compares latency/throughput/RAM/CPU only. | Measured task score/retention is never passed into comparison reports. |
| 10 | Benchmark comparison → Provenance validation | `VERIFIED_INTEGRATION` | `ExperimentComparator.validate_pair()` calls `ReproducibilityValidator.validate_pair()` when records have provenance. | Wiring exists. Benchmark records now include provenance. Label conflicts remain (section 6). |
| 11 | Provenance validation → Final experiment report | `IMPLEMENTED_NOT_INTEGRATED` | `ReproducibilityValidator.build_report()` exists but is called only by tests. | No production final-report aggregator combines comparison, reproducibility, and quality. `dashboard\` is empty. |

### Cross-cutting safety gate

| Path | Classification | Finding |
|---|---|---|
| Benchmark runner → preflight | `BLOCKED_BY_HARDWARE` | `BenchmarkRunner.run()` calls `InferencePreflight.check()` before engine creation. Current real gate blocks. |
| Inference controller → preflight | `MISSING` | `AdaptiveInferenceController.execute_inference()` has no preflight call before default engine creation. |
| Model catalog → preflight | `VERIFIED_INTEGRATION` | `preflight_recommended_download()` gates the recommended download. Current real gate blocks download. |
| Cloud adapter → preflight | `MISSING` | Cloud manifest preparation does not invoke local preflight; it is explicitly separated as cloud work. |

## Disconnected modules

1. `engine\hardware\analyzer.py`
   - Not imported by any production engine pipeline module.
   - Only used by `evidence\audit_demonstrations.py`.
   - Its values are not consumed by feasibility, scheduler, benchmark, or provenance.

2. `engine\models\model_analyzer.py`
   - Not imported by benchmark, controller, catalog, or optimizer.
   - Only used by the audit script.
   - GGUF metadata/quantization is not parsed.

3. `engine\models\model_catalog.py`
   - Has `to_optimizer_configurations()`, but no production caller.
   - Candidate metadata is not connected to benchmark runner model selection.

4. `engine\evaluation\response_evaluator.py`
   - Not called from benchmark runner, controller, comparator, or report generation.
   - Existing evaluation uses hardcoded simulated responses in the audit script.

5. `engine\cloud\cloud_experiment_adapter.py`
   - Imported only by tests.
   - No production code imports or invokes it.
   - Correctly prepared-only; no cloud execution exists.

6. `ReproducibilityValidator.build_report()`
   - Used only by `tests\test_reproducibility.py`.
   - Production comparison embeds `validate_pair()` output but does not generate the auditable reproducibility report artifact.

7. `dashboard\`
   - Empty.
   - No report consumer, UI, or final dashboard artifact exists.

## Duplicate or overlapping responsibilities

| Concern | Locations | Finding |
|---|---|---|
| Memory snapshots | `HardwareAnalyzer.get_memory_info()`, `ResourceFeasibilityEngine.get_memory_budget()`, `DynamicMemoryManager.get_memory_snapshot()`, `InferencePreflight.get_memory_snapshot()`, `SystemRuntimeMonitor.capture_sample()`, `collect_static_hardware_metadata()` | Six independent snapshot implementations. No canonical `HardwareSnapshot` object. Values can differ between stages. |
| Configuration schema | `configuration_optimizer.py`, `model_catalog.py`, `experiment_configs.py`, `benchmark_runner.py` | Optimizer uses model-size/kv-cache/overhead fields; experiment configs use generation/runtime settings; benchmark records flatten them again. No single config model. |
| Quality meaning | `quality_budget.py`, `response_evaluator.py`, `model_catalog.py` | `quality_retention_estimate`, measured `task_completion_score`, and `measured_quality_retention=None` coexist without integration. |
| Labels/claims | `execution_labels.py`, controller `evidence_label`/`claim_label`, benchmark `measurement_labels`, provenance `measurement_status`/`claim_label`, comparator `claim_label` | Multiple overlapping labels with inconsistent semantics. |
| Runtime evidence | Baseline engine RSS thread, `SystemRuntimeMonitor`, preflight before/after snapshots | Useful but separate metric paths; no unified metric contract beyond JSON dictionaries. |
| Report writing | `BenchmarkRunner.save_record()`, `ExperimentComparator.save_report()`, `CloudExperimentAdapter.save_manifest()`, `ReproducibilityValidator.save_report()` | Multiple JSON writers; no final report assembler. |

## Incorrect execution-label or provenance paths

1. **Mock benchmark records are classified as local CPU execution.**
   - `BenchmarkRunner.__init__()` can default to an injected engine but `_build_provenance()` hardcodes:
     - `execution_class = "LOCAL_CPU_EXECUTION"`
   - Safe probe confirmed:
     - `evidence_label = MOCK_TEST`
     - `execution_class = LOCAL_CPU_EXECUTION`
     - `resolved_class = LOCAL_CPU_EXECUTION`
     - `measurement_status = MOCKED`
   - `resolve_execution_class()` checks `execution_class` before `evidence_label`, so the contradiction is resolved in favor of the wrong class.
   - Effect: mock runs can be treated as local CPU class records.

2. **Mock records still receive measured labels.**
   - `BenchmarkRunner.run()` writes `measurement_labels` containing:
     - `MEASURED_CPU`, `MEASURED_RAM`, `MEASURED_LATENCY`, `MEASURED_TOKEN_THROUGHPUT`
   - This happens even when `measurement_status = MOCKED`.
   - Internal contradiction: `MOCKED` vs `MEASURED_*`.

3. **Comparator can emit a misleading claim label.**
   - `ExperimentComparator.compare()` labels mock comparisons as `MEASURED_FROM_MOCK_RECORDS`.
   - `ReproducibilityValidator` rejects claim labels containing `MEASURED` for mock/estimated statuses, but comparator reports are not checked by that rule.
   - Benchmark-generated mock records have provenance `execution_class=LOCAL_CPU_EXECUTION`; therefore comparator may emit `MEASURED_FROM_SUPPLIED_RECORDS` instead of a mock label.

4. **Inference controller labels success too strongly.**
   - `execute_inference()` sets `execution_class = LOCAL_CPU_EXECUTION` unconditionally.
   - On success it sets `claim_label = self.evidence_label`; with the default engine this becomes `REAL_EXECUTION`.
   - There is no preflight check, no provenance record, no measurement status, and no quality evaluation in that path.
   - Injected-engine default label `INJECTED_ENGINE_NOT_CLASSIFIED` is not in `EXECUTION_CLASSES`.

5. **Blocked benchmark records retain execution-class labels.**
   - Blocked records are written with `execution_class = LOCAL_CPU_EXECUTION` and the runner's `evidence_label`.
   - `measurement_status = BLOCKED` is present in provenance, which is correct, but top-level labels can still be read as execution evidence if consumers ignore provenance.

6. **Cloud normalization mixes execution class with claim label.**
   - `normalize_result()` sets top-level `claim_label = CLOUD_EXECUTION` even when `raw_status` falls back to `ESTIMATED`.
   - Provenance correctly uses `ESTIMATED_RESULT` in that case, but top-level fields disagree.
   - Prepared cloud manifests have dataset defaults `UNSPECIFIED`; reproducibility validation would reject them if invoked, but the adapter does not invoke validation.

7. **Provenance strictness does not check record-level evidence label.**
   - Builder sets `execution_label = execution_class`.
   - Validator checks `execution_label == execution_class`.
   - It does not check consistency with the record's top-level `evidence_label`, `measurement_labels`, or `status`.

## Minimum work required before a real baseline experiment

1. Keep the 2 GB RAM gate unchanged. Do not attempt any model work until preflight returns `ALLOW_INFERENCE`; do not download until it returns `ALLOW_MODEL_DOWNLOAD`.
2. Obtain and verify one local GGUF model only after download is explicitly allowed; record source, license, file size, and SHA256 hash.
3. Introduce one canonical execution context used by controller, benchmark runner, scheduler, and provenance:
   - hardware snapshot
   - memory snapshot
   - execution class
   - evidence label
   - measurement status
   - generation settings
   - runtime settings
4. Fix label creation before any real run:
   - derive `execution_class` from the evidence source, not hardcoded `LOCAL_CPU_EXECUTION`;
   - remove `MEASURED_*` labels from mock runs;
   - make `claim_label` consistent with `measurement_status`;
   - reject conflicting labels in `resolve_execution_class()`.
5. Call preflight inside `AdaptiveInferenceController.execute_inference()` before engine creation.
6. Pass the scheduler plan into the engine/benchmark call so plan `cpu_threads` is actually used.
7. Add provenance to controller results, not only benchmark records.
8. Add a fake-engine end-to-end integration test covering the whole chain before allowing real execution.
9. For a real baseline run, use `BenchmarkRunner.run()` with the real `BaselineInferenceEngine`, real preflight, and a verified model path; produce one record and one provenance manifest.
10. Do not claim optimization gain until a paired experiment, measured quality evaluation, reproducibility validation, and final report all exist.

## Recommended next three development milestones

### Milestone 1 — Integration spine and label integrity

Goal: make the architecture chain coherent without real inference.

Required work:

- canonical execution context / hardware snapshot;
- preflight in controller;
- scheduler-plan consumption by engine;
- strict label and claim reconciliation;
- fix mock vs local vs cloud classification;
- one full fake-engine integration test from hardware/planning to final JSON artifact.

Exit criteria:

- no record can be both `MOCKED` and labeled `MEASURED_*`;
- no injected engine can resolve to `LOCAL_CPU_EXECUTION`;
- reproduced unit suite plus new integration test pass;
- still no real inference.

### Milestone 2 — Single gated baseline experiment

Goal: run one verified real baseline only after safety allows.

Required work:

- RAM/preflight allow state confirmed;
- verified GGUF file hash/source/license;
- real `BenchmarkRunner.run()` record;
- real runtime metrics from `BaselineInferenceEngine` + `SystemRuntimeMonitor`;
- provenance validation of the produced record;
- explicit status for baseline evidence.

Exit criteria:

- one real baseline record exists in a controlled output location;
- record proves real local CPU inference with real output;
- no optimization/quality-retention claim is made yet.

### Milestone 3 — Paired experiment with measured quality and final report

Goal: produce a defensible comparison report.

Required work:

- connect evaluation dataset prompts to baseline/optimized runs;
- collect real responses for both configurations;
- run `QualityEvaluator` on those responses;
- feed measured retention into the final report;
- run `ExperimentComparator` and `ReproducibilityValidator.build_report()`;
- assemble one final experiment report from comparison + provenance + quality;
- keep cloud results in a separate execution class.

Exit criteria:

- final report includes performance metrics, measured quality, provenance validation, label status, and claim limits;
- cloud/local/mock cannot be mixed;
- no claim beyond the supplied dataset and measured conditions.

## Test coverage

| Test file | Test count | Covers |
|---|---:|---|
| `tests\test_baseline_engine.py` | 10 | CLI command construction, validation, parsing, runtime injection |
| `tests\test_benchmark_runner.py` | 7 | Mock-engine records, blocked preflight, failure records, paired report |
| `tests\test_cloud_experiment_adapter.py` | 6 | Manifest preparation, setup cell, normalization guards |
| `tests\test_configuration_optimizer.py` | 4 | Feasible selection and estimate preservation |
| `tests\test_execution_scheduler.py` | 9 | CPU plans, memory rejection, validation |
| `tests\test_experiment_comparison.py` | 4 | Comparison validation and claim labels |
| `tests\test_experiment_provenance.py` | 7 | Provenance fields, IDs, hashes, validation |
| `tests\test_feasibility.py` | 5 | Memory budget and feasibility logic |
| `tests\test_inference_controller.py` | 13 | Planning, allocation, failure, timeout, injected engine |
| `tests\test_memory_manager.py` | 8 | Logical allocation, release, overcommit |
| `tests\test_model_catalog.py` | 5 | Candidate metadata and download gate behavior |
| `tests\test_preflight.py` | 8 | RAM/disk/model gates |
| `tests\test_quality_budget.py` | 5 | Quality floor and memory rejection |
| `tests\test_reproducibility.py` | 15 | Manifest/pair validation and report generation |
| `tests\test_response_evaluator.py` | 7 | Dataset loading, scoring, comparison |
| `tests\test_runtime_monitor.py` | 4 | Null and system monitor behavior |
| **Total** | **117** | **Unit-level only** |

Coverage gaps:

- no `test_hardware_analyzer.py`;
- no `test_model_analyzer.py`;
- no end-to-end integration test;
- no real inference test;
- no final experiment report test;
- no test asserting consistency between top-level labels and provenance labels;
- no dashboard/report-consumer test.

## Safety confirmation

During this audit:

- no model was downloaded;
- no local inference was run;
- no cloud job was run;
- no process was terminated;
- no safety gate was changed;
- the 2 GB RAM threshold remains unchanged;
- existing evidence and test results were preserved;
- only `docs\ELASTICMIND_ARCHITECTURE_AUDIT_V2.md` was created.

Final audit decision: **DO NOT START A REAL EXPERIMENT YET**. Complete Milestone 1 first.
