# WAQB-PI Research Report

- Generated: 2026-11-30T11:25:03.098521+00:00
- Experiment: waqb_pi_20261130T112503024520Z
- Status: COMPLETED_MOCK_TEST
- Claim class: MOCK_TEST

## Evidence

- Execution class: MOCK_TEST
- Measurement status: MOCK_TEST
- Measured records: 0
- Total records: 8
- Reproducibility: 8/8 valid manifests

## Dataset

- Samples: 2
- Version: 1.0
- Task classes: short_factual=2

## Metric Summaries

| Group | Runs | Quality | Latency ms | Memory MB | Tokens/s |
|---|---:|---|---|---|---|
| exploration | 4 | 0.3333 (p95 0.3333, CI 0.3333-0.3333) | 1.75 (p95 1.8, CI 1.7-1.8) | 103.84 (p95 105.12, CI 102.56-105.12) | 4852.9400000000005 (p95 5000.0, CI 4705.88-5000.0) |
| exploration::ctx256_t2_o64 | 2 | 0.3333 (p95 0.3333, CI 0.3333-0.3333) | 1.75 (p95 1.795, CI 1.7-1.8) | 102.56 (p95 102.56, CI 102.56-102.56) | 4852.9400000000005 (p95 4985.294, CI 4705.88-5000.0) |
| exploration::ctx512_t2_o96 | 2 | 0.3333 (p95 0.3333, CI 0.3333-0.3333) | 1.75 (p95 1.795, CI 1.7-1.8) | 105.12 (p95 105.12, CI 105.12-105.12) | 4852.9400000000005 (p95 4985.294, CI 4705.88-5000.0) |
| static_low_resource | 2 | 0.3333 (p95 0.3333, CI 0.3333-0.3333) | 1.75 (p95 1.795, CI 1.7-1.8) | 102.56 (p95 102.56, CI 102.56-102.56) | 4852.9400000000005 (p95 4985.294, CI 4705.88-5000.0) |
| static_low_resource::ctx256_t2_o64 | 2 | 0.3333 (p95 0.3333, CI 0.3333-0.3333) | 1.75 (p95 1.795, CI 1.7-1.8) | 102.56 (p95 102.56, CI 102.56-102.56) | 4852.9400000000005 (p95 4985.294, CI 4705.88-5000.0) |
| full_waqb_pi | 2 | 0.3333 (p95 0.3333, CI 0.3333-0.3333) | 1.75 (p95 1.795, CI 1.7-1.8) | 105.12 (p95 105.12, CI 105.12-105.12) | 4852.9400000000005 (p95 4985.294, CI 4705.88-5000.0) |
| full_waqb_pi::ctx512_t2_o96 | 2 | 0.3333 (p95 0.3333, CI 0.3333-0.3333) | 1.75 (p95 1.795, CI 1.7-1.8) | 105.12 (p95 105.12, CI 105.12-105.12) | 4852.9400000000005 (p95 4985.294, CI 4705.88-5000.0) |

## Pareto Frontier

No measured Pareto frontier is available. Mock or estimated records are excluded from measured optimization.

## Ablations

| Ablation | Status | Selection bases |
|---|---|---|
| static_low_resource | COMPLETED | STATIC_MIN_WORKLOAD_FEASIBLE |
| full_waqb_pi | COMPLETED | ESTIMATED_FALLBACK_FULL |

## Paired Comparisons

- Pairs checked: 0
- Valid pairs: 0

## Limitations

- Sampled process RSS does not guarantee absolute peak memory.
- TTFT is reported only when the runtime supplies a TTFT field.
- Quality applies only to the supplied deterministic dataset.
- No novelty claim is made without a literature review.
- Planning memory ledgers are logical only and do not reserve RAM.
- Mock trials are not measured model execution and cannot support performance claims.

## Unsupported Claims

- No general model intelligence claim is supported.
- No research novelty claim is supported without a literature review.
- No performance improvement claim is supported unless measured local execution records are present.
- Cloud results, if any, are not local laptop CPU results.

## Outputs

- json: C:\Users\ELCOT\Documents\ElasticMind\benchmarks\waqb_smoke\waqb_pi_report.json
- csv: C:\Users\ELCOT\Documents\ElasticMind\benchmarks\waqb_smoke\waqb_pi_runs.csv
- quality_latency_svg: C:\Users\ELCOT\Documents\ElasticMind\benchmarks\waqb_smoke\waqb_pi_pareto_quality_latency.svg
- quality_memory_svg: C:\Users\ELCOT\Documents\ElasticMind\benchmarks\waqb_smoke\waqb_pi_pareto_quality_memory.svg
