import argparse
import json
from pathlib import Path

from engine.evaluation.execution_labels import MOCK_TEST
from engine.experiments.waqb_config import ABLATIONS
from engine.experiments.waqb_report import WaqbReportGenerator
from engine.experiments.waqb_runner import (
    DeterministicMockInferenceEngine,
    MockPreflight,
    WaqbExperimentRunner
)
from engine.inference.benchmark_runner import BenchmarkRunner
from engine.inference.preflight import InferencePreflight


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description="Run WAQB-PI mock or explicitly authorized real trials."
    )
    parser.add_argument("--mode", choices=("mock", "real"), default="mock")
    parser.add_argument(
        "--model-path",
        default=str(PROJECT_ROOT / "models" / "mock_model.gguf")
    )
    parser.add_argument("--dataset-path")
    parser.add_argument("--output-dir")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--configs", type=int)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quality-floor", type=float)
    parser.add_argument("--max-latency-ms", type=float)
    parser.add_argument("--max-memory-mb", type=float)
    parser.add_argument(
        "--ablations",
        nargs="+",
        choices=ABLATIONS,
        default=list(ABLATIONS)
    )
    return parser


def build_benchmark_runner(args, output_dir):
    if args.mode == "mock":
        return BenchmarkRunner(
            preflight=MockPreflight(),
            inference_engine_factory=DeterministicMockInferenceEngine,
            output_dir=output_dir,
            evidence_label=MOCK_TEST,
            dataset_id="waqb_evaluation_v1",
            dataset_version="1.0"
        )

    return BenchmarkRunner(
        preflight=InferencePreflight(),
        output_dir=output_dir,
        evidence_label="REAL_EXECUTION",
        dataset_id="waqb_evaluation_v1",
        dataset_version="1.0"
    )


def main(argv=None):
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else PROJECT_ROOT / "benchmarks"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    benchmark_runner = build_benchmark_runner(args, output_dir)

    runner = WaqbExperimentRunner(
        benchmark_runner=benchmark_runner,
        model_path=Path(args.model_path),
        dataset_path=args.dataset_path,
        repetitions=args.repetitions,
        warmup_runs=args.warmups,
        seed=args.seed,
        allow_real_inference=args.mode == "real",
        sample_limit=args.samples,
        configuration_limit=args.configs,
        ablations=args.ablations,
        quality_floor=args.quality_floor,
        max_latency_ms=args.max_latency_ms,
        max_memory_mb=args.max_memory_mb
    )

    result = runner.run()
    report_generator = WaqbReportGenerator(output_dir=output_dir)
    report = report_generator.generate(result)

    summary = {
        "status": result["status"],
        "claim_class": report["evidence"]["claim_class"],
        "execution_class": report["evidence"]["execution_class"],
        "outputs": report["outputs"]
    }
    print(json.dumps(summary, indent=2))
    return 0 if result["status"] != "BLOCKED_BY_PREFLIGHT" else 2


if __name__ == "__main__":
    raise SystemExit(main())
