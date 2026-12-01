import csv
import html
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from engine.analysis.cohort import classify_cohort
from engine.analysis.statistics import summarize_values
from engine.evaluation.execution_labels import (
    CLOUD_EXECUTION,
    LOCAL_CPU_EXECUTION,
    MEASURED
)
from engine.experiments.reproducibility import ReproducibilityValidator
from engine.inference.experiment_comparison import ExperimentComparator
from engine.pareto.analysis import extract_metrics, pareto_frontier


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class WaqbReportError(ValueError):
    pass


def _finite_number(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and value == value
        and value not in (float("inf"), float("-inf"))
    )


def _safe_name(value):
    cleaned = "".join(
        char if char.isalnum() or char in ("-", "_", ".") else "_"
        for char in str(value)
    )
    return cleaned.strip("_")[:60] or "waqb_pi"


class WaqbReportGenerator:
    def __init__(
        self,
        output_dir=None,
        comparator=None,
        reproducibility_validator=None
    ):
        self.output_dir = (
            Path(output_dir) if output_dir else PROJECT_ROOT / "benchmarks"
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.comparator = comparator or ExperimentComparator(
            output_dir=self.output_dir,
            require_provenance=True
        )
        self.reproducibility_validator = (
            reproducibility_validator or ReproducibilityValidator()
        )

    @staticmethod
    def _records(experiment_result):
        records = []
        exploration = experiment_result.get("exploration")
        if isinstance(exploration, dict):
            records.extend(exploration.get("records", []))
        for ablation in experiment_result.get("ablations", {}).values():
            records.extend(ablation.get("records", []))
        return records

    def _metric_summaries(self, records):
        grouped = {}

        def add(group_name, record):
            metrics = extract_metrics(record)
            group = grouped.setdefault(group_name, {
                "run_count": 0,
                "quality": [],
                "latency_ms": [],
                "memory_mb": [],
                "tokens_per_second": [],
                "ttft_ms": []
            })
            group["run_count"] += 1
            for key in (
                "quality",
                "latency_ms",
                "memory_mb",
                "tokens_per_second",
                "ttft_ms"
            ):
                value = metrics.get(key)
                if _finite_number(value):
                    group[key].append(value)

        for record in records:
            experiment = record.get("experiment", {})
            ablation = experiment.get("ablation", "unknown")
            config_id = extract_metrics(record)["config_id"] or "unknown"
            add(f"{ablation}", record)
            add(f"{ablation}::{config_id}", record)

        summaries = {}
        for name, group in grouped.items():
            summaries[name] = {
                "run_count": group["run_count"],
                "summaries": {
                    key: summarize_values(values)
                    for key, values in group.items()
                    if key != "run_count"
                }
            }
        return summaries

    def _pair_validations(self, records):
        baseline = []
        candidate = []

        for record in records:
            experiment = record.get("experiment", {})
            if experiment.get("phase") != "MEASURED":
                continue
            if experiment.get("ablation") == "static_high_quality":
                baseline.append(record)
            elif experiment.get("ablation") == "full_waqb_pi":
                candidate.append(record)

        def key(record):
            experiment = record.get("experiment", {})
            metrics = extract_metrics(record)
            return (
                experiment.get("repetition"),
                metrics["sample_id"],
                metrics["config_id"]
            )

        candidate_by_key = {key(record): record for record in candidate}
        validations = []

        for record in baseline:
            match = candidate_by_key.get(key(record))
            if match is None:
                continue
            validation = self.comparator.validate_pair(record, match)
            validations.append({
                "baseline_run_id": record.get("run_id"),
                "candidate_run_id": match.get("run_id"),
                "valid": validation.get("valid"),
                "reasons": validation.get("reasons"),
                "claim_label": validation.get("claim_label")
            })

        return {
            "pair_count": len(validations),
            "valid_pair_count": sum(
                1 for item in validations if item["valid"]
            ),
            "pairs": validations
        }

    def _reproducibility_summary(self, records):
        valid = 0
        comparable = 0
        reasons = []

        for record in records:
            result = self.reproducibility_validator.validate_manifest(record)
            if result.get("valid"):
                valid += 1
            if result.get("can_compare"):
                comparable += 1
            reasons.extend(result.get("reasons", []))

        unique_reasons = list(dict.fromkeys(reasons))

        return {
            "manifest_count": len(records),
            "valid_manifest_count": valid,
            "comparable_manifest_count": comparable,
            "reason_count": len(reasons),
            "sample_reasons": unique_reasons[:10]
        }

    def _frontier_table(self, records):
        table = []
        for record in records:
            metrics = extract_metrics(record)
            table.append({
                "config_id": metrics["config_id"],
                "workload_class": metrics["workload_class"],
                "quality": metrics["quality"],
                "latency_ms": metrics["latency_ms"],
                "memory_mb": metrics["memory_mb"],
                "run_id": metrics["run_id"]
            })
        return table

    def _write_json(self, report, prefix):
        path = self.output_dir / f"{prefix}_report.json"
        path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )
        return path

    def _write_csv(self, records, prefix):
        path = self.output_dir / f"{prefix}_runs.csv"
        fields = (
            "run_id",
            "ablation",
            "phase",
            "repetition",
            "sample_id",
            "task_class",
            "config_id",
            "execution_class",
            "measurement_status",
            "quality",
            "latency_ms",
            "memory_mb",
            "tokens_per_second",
            "ttft_ms",
            "selection_basis"
        )

        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()

            for record in records:
                metrics = extract_metrics(record)
                experiment = record.get("experiment", {})
                writer.writerow({
                    "run_id": metrics["run_id"],
                    "ablation": experiment.get("ablation"),
                    "phase": experiment.get("phase"),
                    "repetition": experiment.get("repetition"),
                    "sample_id": metrics["sample_id"],
                    "task_class": metrics["workload_class"],
                    "config_id": metrics["config_id"],
                    "execution_class": record.get("execution_class"),
                    "measurement_status": record.get("measurement_status"),
                    "quality": metrics["quality"],
                    "latency_ms": metrics["latency_ms"],
                    "memory_mb": metrics["memory_mb"],
                    "tokens_per_second": metrics["tokens_per_second"],
                    "ttft_ms": metrics["ttft_ms"],
                    "selection_basis": experiment.get("selection_basis")
                })

        return path

    @staticmethod
    def _svg_text(value, default=""):
        if value is None:
            return default
        return str(value)

    def _write_scatter_svg(self, records, x_key, y_key, title, path):
        points = []
        for record in records:
            metrics = extract_metrics(record)
            x_value = metrics.get(x_key)
            y_value = metrics.get(y_key)
            if _finite_number(x_value) and _finite_number(y_value):
                points.append((float(x_value), float(y_value)))

        width = 760
        height = 420
        left = 70
        top = 50
        right = 30
        bottom = 60
        plot_width = width - left - right
        plot_height = height - top - bottom

        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{width}" height="{height}" viewBox="0 0 '
            f'{width} {height}">',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            f'<text x="{left}" y="28" font-size="18" '
            f'font-family="Arial">{html.escape(title)}</text>'
        ]

        if not points:
            parts.append(
                f'<text x="{left}" y="{top + 40}" font-size="14" '
                f'font-family="Arial">No verified measured records '
                f'available for Pareto plotting.</text>'
            )
            parts.append("</svg>")
            path.write_text("\n".join(parts), encoding="utf-8")
            return path

        x_values = [point[0] for point in points]
        y_values = [point[1] for point in points]
        x_min = min(x_values)
        x_max = max(x_values)
        y_min = min(y_values)
        y_max = max(y_values)
        x_range = x_max - x_min or 1.0
        y_range = y_max - y_min or 1.0

        parts.extend([
            f'<line x1="{left}" y1="{top}" x2="{left}" '
            f'y2="{height - bottom}" stroke="#333"/>',
            f'<line x1="{left}" y1="{height - bottom}" '
            f'x2="{width - right}" y2="{height - bottom}" stroke="#333"/>',
            f'<text x="{left}" y="{height - 18}" font-size="13" '
            f'font-family="Arial">{html.escape(x_key)}</text>',
            f'<text x="8" y="{top + 10}" font-size="13" '
            f'font-family="Arial">{html.escape(y_key)}</text>'
        ])

        for x_value, y_value in points:
            px = left + (x_value - x_min) / x_range * plot_width
            py = height - bottom - (y_value - y_min) / y_range * plot_height
            parts.append(
                f'<circle cx="{px:.2f}" cy="{py:.2f}" r="4" '
                f'fill="#1f77b4" opacity="0.75"/>'
            )

        parts.append("</svg>")
        path.write_text("\n".join(parts), encoding="utf-8")
        return path

    @staticmethod
    def _format_summary(summary):
        if not summary:
            return "-"
        mean = summary.get("mean")
        p95 = summary.get("p95")
        low = summary.get("bootstrap_ci_low")
        high = summary.get("bootstrap_ci_high")
        return (
            f"{WaqbReportGenerator._svg_text(mean, '-')} "
            f"(p95 {WaqbReportGenerator._svg_text(p95, '-')}, "
            f"CI {WaqbReportGenerator._svg_text(low, '-')}"
            f"-{WaqbReportGenerator._svg_text(high, '-')})"
        )

    def _write_markdown(self, report, prefix):
        path = self.output_dir / f"{prefix}_report.md"
        lines = []
        lines.append("# WAQB-PI Research Report")
        lines.append("")
        lines.append(
            f"- Generated: {report['generated_at_utc']}"
        )
        lines.append(
            f"- Experiment: {report['experiment_id']}"
        )
        lines.append(
            f"- Status: {report['status']}"
        )
        lines.append(
            f"- Claim class: {report['evidence']['claim_class']}"
        )
        lines.append("")
        lines.append("## Evidence")
        lines.append("")
        lines.append(
            f"- Execution class: "
            f"{report['evidence']['execution_class']}"
        )
        lines.append(
            f"- Measurement status: "
            f"{report['evidence']['measurement_status']}"
        )
        lines.append(
            f"- Measured records: "
            f"{report['evidence']['measured_record_count']}"
        )
        lines.append(
            f"- Total records: {report['evidence']['record_count']}"
        )
        lines.append(
            f"- Reproducibility: "
            f"{report['reproducibility']['valid_manifest_count']}/"
            f"{report['reproducibility']['manifest_count']} valid manifests"
        )
        lines.append("")
        lines.append("## Dataset")
        lines.append("")
        lines.append(
            f"- Samples: {report['dataset']['sample_count']}"
        )
        lines.append(
            f"- Version: {report['dataset']['dataset_version']}"
        )
        lines.append(
            "- Task classes: "
            + ", ".join(
                f"{key}={value}"
                for key, value in
                report["dataset"]["task_class_counts"].items()
            )
        )
        lines.append("")
        lines.append("## Metric Summaries")
        lines.append("")
        lines.append("| Group | Runs | Quality | Latency ms | Memory MB | Tokens/s |")
        lines.append("|---|---:|---|---|---|---|")

        for name, item in report["metric_summaries"].items():
            summaries = item["summaries"]
            lines.append(
                f"| {name} | {item['run_count']} | "
                f"{self._format_summary(summaries['quality'])} | "
                f"{self._format_summary(summaries['latency_ms'])} | "
                f"{self._format_summary(summaries['memory_mb'])} | "
                f"{self._format_summary(summaries['tokens_per_second'])} |"
            )

        lines.append("")
        lines.append("## Pareto Frontier")
        lines.append("")

        if report["pareto_frontier"]:
            lines.append("| Config | Workload | Quality | Latency ms | Memory MB |")
            lines.append("|---|---|---:|---:|---:|")
            for row in report["pareto_frontier"]:
                lines.append(
                    f"| {row['config_id']} | {row['workload_class']} | "
                    f"{row['quality']} | {row['latency_ms']} | "
                    f"{row['memory_mb']} |"
                )
        else:
            lines.append(
                "No measured Pareto frontier is available. Mock or "
                "estimated records are excluded from measured optimization."
            )

        lines.append("")
        lines.append("## Ablations")
        lines.append("")
        lines.append("| Ablation | Status | Selection bases |")
        lines.append("|---|---|---|")
        for ablation, item in report["ablations"].items():
            bases = ", ".join(sorted(set(item["selection_bases"])))
            lines.append(
                f"| {ablation} | {item['status']} | {bases} |"
            )

        lines.append("")
        lines.append("## Paired Comparisons")
        lines.append("")
        lines.append(
            f"- Pairs checked: "
            f"{report['paired_comparisons']['pair_count']}"
        )
        lines.append(
            f"- Valid pairs: "
            f"{report['paired_comparisons']['valid_pair_count']}"
        )
        lines.append("")
        lines.append("## Limitations")
        lines.append("")
        for limitation in report["limitations"]:
            lines.append(f"- {limitation}")
        lines.append("")
        lines.append("## Unsupported Claims")
        lines.append("")
        for claim in report["unsupported_claims"]:
            lines.append(f"- {claim}")
        lines.append("")
        lines.append("## Outputs")
        lines.append("")
        for name, value in report["outputs"].items():
            lines.append(f"- {name}: {value}")
        lines.append("")

        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def generate(self, experiment_result, prefix="waqb_pi"):
        if not isinstance(experiment_result, dict):
            raise WaqbReportError("experiment_result must be a dictionary.")

        prefix = _safe_name(prefix)
        records = self._records(experiment_result)
        cohort_class = classify_cohort(records)

        measured_records = [
            record for record in records
            if record.get("measurement_status") == MEASURED
            and record.get("execution_class") in (
                LOCAL_CPU_EXECUTION,
                CLOUD_EXECUTION
            )
        ]

        frontier_records = []
        if cohort_class == "MEASURED_CLOUD":
            frontier_records = pareto_frontier(
                measured_records,
                allowed_execution_classes=(CLOUD_EXECUTION,)
            )
        elif cohort_class == "MEASURED_LOCAL":
            frontier_records = pareto_frontier(
                measured_records,
                allowed_execution_classes=(LOCAL_CPU_EXECUTION,)
            )

        report = {
            "schema_version": "1.0",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "experiment_id": experiment_result.get("experiment_id"),
            "status": experiment_result.get("status"),
            "measurement_type": experiment_result.get("measurement_type"),
            "dataset": deepcopy(experiment_result.get("dataset", {})),
            "evidence": {
                "claim_class": cohort_class,
                "execution_class": experiment_result.get("execution_class"),
                "measurement_status": (
                    MEASURED if cohort_class.startswith("MEASURED")
                    else cohort_class
                ),
                "record_count": len(records),
                "measured_record_count": len(measured_records)
            },
            "preflight": deepcopy(experiment_result.get("preflight", {})),
            "metric_summaries": self._metric_summaries(records),
            "pareto_frontier": self._frontier_table(frontier_records),
            "ablations": {
                name: {
                    "status": item.get("status"),
                    "selection_bases": item.get("selection_bases", [])
                }
                for name, item in
                experiment_result.get("ablations", {}).items()
            },
            "paired_comparisons": self._pair_validations(records),
            "reproducibility": self._reproducibility_summary(records),
            "limitations": list(experiment_result.get("limitations", [])),
            "unsupported_claims": [
                "No general model intelligence claim is supported.",
                "No research novelty claim is supported without "
                "a literature review.",
                "No performance improvement claim is supported unless "
                "measured local execution records are present.",
                "Cloud results, if any, are not local laptop CPU results."
            ],
            "outputs": {}
        }

        report["outputs"]["json"] = str(
            self._write_json(report, prefix)
        )
        report["outputs"]["csv"] = str(
            self._write_csv(records, prefix)
        )
        report["outputs"]["quality_latency_svg"] = str(
            self._write_scatter_svg(
                frontier_records,
                "latency_ms",
                "quality",
                "Measured Pareto frontier: quality vs latency",
                self.output_dir / f"{prefix}_pareto_quality_latency.svg"
            )
        )
        report["outputs"]["quality_memory_svg"] = str(
            self._write_scatter_svg(
                frontier_records,
                "memory_mb",
                "quality",
                "Measured Pareto frontier: quality vs memory",
                self.output_dir / f"{prefix}_pareto_quality_memory.svg"
            )
        )
        report["outputs"]["markdown"] = str(
            self._write_markdown(report, prefix)
        )

        report_path = Path(report["outputs"]["json"])
        final_payload = json.loads(report_path.read_text(encoding="utf-8"))
        final_payload["outputs"]["json"] = str(report_path)
        report_path.write_text(
            json.dumps(final_payload, indent=2),
            encoding="utf-8"
        )

        return report
