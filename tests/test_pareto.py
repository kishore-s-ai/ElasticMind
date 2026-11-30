import unittest

from engine.evaluation.execution_labels import (
    BLOCKED,
    CLOUD_EXECUTION,
    ESTIMATED,
    ESTIMATED_RESULT,
    FAILED,
    LOCAL_CPU_EXECUTION,
    MEASURED,
    MOCKED,
    MOCK_TEST,
    PREPARED_NOT_EXECUTED,
    make_execution_context
)
from engine.pareto import (
    DIRECTIONS,
    OBJECTIVES,
    ParetoError,
    build_measured_dataset,
    dominates,
    extract_metrics,
    filter_feasible,
    knee_point,
    pareto_frontier,
    quality_retention_percent,
    rank_configurations,
    select_pareto_configuration,
    validate_measurement_record
)


def make_record(name, quality, latency_seconds, memory_mb, context=None):
    record = dict(
        context
        or make_execution_context(
            "LOCAL_CPU_EXECUTION",
            MEASURED,
            LOCAL_CPU_EXECUTION
        )
    )
    record.update({
        "success": True,
        "status": "COMPLETED",
        "run_id": "run-" + name,
        "configuration": {"name": name},
        "workload": {
            "task_class": "reasoning",
            "sample_id": "sample-" + name
        },
        "quality": {"score": quality},
        "inference": {
            "elapsed_seconds": latency_seconds,
            "peak_sampled_process_ram_mb": memory_mb,
            "tokens_per_second": 100.0,
            "ttft_ms": latency_seconds * 100
        }
    })
    return record


def metric_values(quality, latency_ms, memory_mb):
    return {
        "quality": quality,
        "latency_ms": latency_ms,
        "memory_mb": memory_mb
    }


class TestExtractMetrics(unittest.TestCase):

    def test_extracts_preferred_record_shapes(self):
        record = make_record("baseline", 0.9, 0.25, 512.0)

        metrics = extract_metrics(record)

        self.assertEqual(set(metrics), {
            "quality",
            "latency_ms",
            "memory_mb",
            "tokens_per_second",
            "ttft_ms",
            "config_id",
            "workload_class",
            "sample_id",
            "run_id"
        })
        self.assertEqual(metrics["quality"], 0.9)
        self.assertEqual(metrics["latency_ms"], 250.0)
        self.assertEqual(metrics["memory_mb"], 512.0)
        self.assertEqual(metrics["tokens_per_second"], 100.0)
        self.assertEqual(metrics["ttft_ms"], 25.0)
        self.assertEqual(metrics["config_id"], "baseline")
        self.assertEqual(metrics["workload_class"], "reasoning")
        self.assertEqual(metrics["sample_id"], "sample-baseline")
        self.assertEqual(metrics["run_id"], "run-baseline")

    def test_extracts_alternative_record_shapes(self):
        record = make_record("alternative", 0.7, 0.1, 100.0)
        record["quality"] = {"task_completion_score": 0.72}
        record["inference"] = {
            "tokens_per_second": 42.0,
            "first_token_ms": 12.0
        }
        record["metrics"] = {
            "latency_ms": 80.0,
            "memory_mb": 256.0,
            "ttft_ms": 15.0
        }
        del record["configuration"]
        del record["workload"]
        record["config_id"] = "top-level-config"
        record["workload_class"] = "summarization"
        record["sample_id"] = "top-level-sample"

        metrics = extract_metrics(record)

        self.assertEqual(metrics["quality"], 0.72)
        self.assertEqual(metrics["latency_ms"], 80.0)
        self.assertEqual(metrics["memory_mb"], 256.0)
        self.assertEqual(metrics["tokens_per_second"], 42.0)
        self.assertEqual(metrics["ttft_ms"], 12.0)
        self.assertEqual(metrics["config_id"], "top-level-config")
        self.assertEqual(metrics["workload_class"], "summarization")
        self.assertEqual(metrics["sample_id"], "top-level-sample")

    def test_extracts_evaluation_quality(self):
        record = make_record("evaluated", 0.4, 0.1, 100.0)
        record["quality"] = {}
        record["evaluation"] = {"task_completion_score": 0.61}

        self.assertEqual(extract_metrics(record)["quality"], 0.61)

    def test_missing_and_non_finite_values_are_none(self):
        record = make_record("broken", 0.9, 0.1, 100.0)
        record["quality"] = {"score": float("nan")}
        record["inference"]["elapsed_seconds"] = float("inf")
        record["inference"]["peak_sampled_process_ram_mb"] = "unknown"
        record["inference"]["tokens_per_second"] = True
        record["inference"]["ttft_ms"] = None

        metrics = extract_metrics(record)

        for field in (
            "quality",
            "latency_ms",
            "memory_mb",
            "tokens_per_second",
            "ttft_ms"
        ):
            self.assertIsNone(metrics[field])

    def test_missing_identifiers_are_none(self):
        record = make_record("plain", 0.9, 0.1, 100.0)
        del record["configuration"]
        del record["workload"]
        del record["run_id"]

        metrics = extract_metrics(record)

        self.assertIsNone(metrics["config_id"])
        self.assertIsNone(metrics["workload_class"])
        self.assertIsNone(metrics["sample_id"])
        self.assertIsNone(metrics["run_id"])


class TestDomination(unittest.TestCase):

    def test_strictly_better_dominates(self):
        a = metric_values(0.9, 100.0, 300.0)
        b = metric_values(0.8, 120.0, 350.0)

        self.assertTrue(dominates(a, b))
        self.assertFalse(dominates(b, a))

    def test_equal_metrics_do_not_dominate(self):
        a = metric_values(0.8, 100.0, 300.0)
        b = metric_values(0.8, 100.0, 300.0)

        self.assertFalse(dominates(a, b))

    def test_tradeoff_does_not_dominate(self):
        a = metric_values(0.9, 200.0, 300.0)
        b = metric_values(0.8, 100.0, 400.0)

        self.assertFalse(dominates(a, b))
        self.assertFalse(dominates(b, a))

    def test_missing_objective_returns_false(self):
        a = metric_values(0.9, 100.0, None)
        b = metric_values(0.8, 120.0, 350.0)

        self.assertFalse(dominates(a, b))
        self.assertFalse(dominates(b, a))

    def test_custom_objective_subset(self):
        a = metric_values(0.9, 200.0, 300.0)
        b = metric_values(0.8, 100.0, 400.0)

        self.assertTrue(dominates(a, b, objectives=("quality",)))
        self.assertTrue(dominates(b, a, objectives=("latency",)))

    def test_unknown_objective_raises(self):
        a = metric_values(0.9, 100.0, 300.0)
        b = metric_values(0.8, 120.0, 350.0)

        with self.assertRaises(ParetoError):
            dominates(a, b, objectives=("accuracy",))

    def test_public_constants(self):
        self.assertEqual(OBJECTIVES, ("quality", "latency", "memory"))
        self.assertEqual(DIRECTIONS["quality"], "maximize")
        self.assertEqual(DIRECTIONS["latency"], "minimize")
        self.assertEqual(DIRECTIONS["memory"], "minimize")


class TestParetoFrontier(unittest.TestCase):

    def setUp(self):
        self.records = [
            make_record("a_high", 0.9, 0.1, 400.0),
            make_record("b_balanced", 0.8, 0.08, 300.0),
            make_record("c_dominated", 0.7, 0.12, 500.0),
            make_record("d_slow", 0.95, 0.2, 450.0)
        ]

    def names(self, records):
        return [
            extract_metrics(record)["config_id"]
            for record in records
        ]

    def test_frontier_keeps_non_dominated_records_in_order(self):
        front = pareto_frontier(self.records)

        self.assertEqual(
            self.names(front),
            ["a_high", "b_balanced", "d_slow"]
        )

    def test_frontier_with_objective_subset(self):
        front = pareto_frontier(self.records, objectives=("quality",))

        self.assertEqual(self.names(front), ["d_slow"])

    def test_frontier_empty_for_non_measured_records(self):
        mocked = make_record(
            "mocked",
            0.9,
            0.1,
            100.0,
            context=make_execution_context(
                MOCK_TEST,
                MOCKED,
                MOCK_TEST
            )
        )

        self.assertEqual(pareto_frontier([mocked]), [])


class TestKneePoint(unittest.TestCase):

    def test_knee_point_is_middle_tradeoff(self):
        records = [
            make_record("a_high", 0.9, 0.1, 400.0),
            make_record("b_middle", 0.8, 0.08, 300.0),
            make_record("c_low", 0.7, 0.06, 200.0)
        ]

        selected = knee_point(records)

        self.assertEqual(
            extract_metrics(selected)["config_id"],
            "b_middle"
        )

    def test_knee_point_all_equal_returns_first(self):
        records = [
            make_record("first", 0.8, 0.1, 200.0),
            make_record("second", 0.8, 0.1, 200.0)
        ]

        selected = knee_point(records)

        self.assertEqual(
            extract_metrics(selected)["config_id"],
            "first"
        )

    def test_knee_point_tie_break_by_original_order(self):
        records = [
            make_record("first", 0.9, 0.1, 200.0),
            make_record("second", 0.8, 0.08, 200.0),
            make_record("third", 0.7, 0.06, 200.0)
        ]

        selected = knee_point(records)

        self.assertEqual(
            extract_metrics(selected)["config_id"],
            "second"
        )

    def test_knee_point_returns_none_without_records(self):
        self.assertIsNone(knee_point([]))


class TestFilterFeasible(unittest.TestCase):

    def setUp(self):
        self.records = [
            make_record("a_high", 0.9, 0.1, 400.0),
            make_record("b_balanced", 0.8, 0.08, 300.0),
            make_record("c_low", 0.7, 0.12, 500.0)
        ]

    def names(self, records):
        return [
            extract_metrics(record)["config_id"]
            for record in records
        ]

    def test_quality_floor(self):
        self.assertEqual(
            self.names(filter_feasible(
                self.records,
                quality_floor=0.8
            )),
            ["a_high", "b_balanced"]
        )

    def test_latency_and_memory_limits(self):
        self.assertEqual(
            self.names(filter_feasible(
                self.records,
                max_latency_ms=100.0
            )),
            ["a_high", "b_balanced"]
        )
        self.assertEqual(
            self.names(filter_feasible(
                self.records,
                max_memory_mb=400.0
            )),
            ["a_high", "b_balanced"]
        )

    def test_all_constraints_combined(self):
        self.assertEqual(
            self.names(filter_feasible(
                self.records,
                quality_floor=0.85,
                max_latency_ms=100.0,
                max_memory_mb=400.0
            )),
            ["a_high"]
        )

    def test_missing_metric_fails_supplied_constraint(self):
        record = make_record("incomplete", 0.9, 0.1, 100.0)
        record["quality"] = {}

        self.assertEqual(
            filter_feasible([record], quality_floor=0.1),
            []
        )

    def test_invalid_constraint_raises(self):
        with self.assertRaises(ParetoError):
            filter_feasible(self.records, quality_floor=float("nan"))


class TestQualityRetention(unittest.TestCase):

    def test_retention_percent(self):
        self.assertEqual(
            quality_retention_percent(0.8, 0.72),
            90.0
        )
        self.assertEqual(
            quality_retention_percent(0.8, 0.7777),
            97.21
        )

    def test_non_positive_baseline_returns_none(self):
        self.assertIsNone(quality_retention_percent(0, 0.9))
        self.assertIsNone(quality_retention_percent(-0.5, 0.9))

    def test_invalid_scores_return_none(self):
        self.assertIsNone(quality_retention_percent(None, 0.9))
        self.assertIsNone(quality_retention_percent(0.8, None))
        self.assertIsNone(
            quality_retention_percent(0.8, float("inf"))
        )


class TestRankConfigurations(unittest.TestCase):

    def test_repeated_non_dominated_sets(self):
        records = [
            make_record("b_balanced", 0.8, 0.08, 300.0),
            make_record("d_lowest", 0.6, 0.2, 600.0),
            make_record("a_high", 0.9, 0.1, 400.0),
            make_record("c_middle", 0.7, 0.12, 500.0)
        ]

        ranked = rank_configurations(records)
        config_ids = [item["config_id"] for item in ranked]

        self.assertEqual(config_ids, [
            "a_high",
            "b_balanced",
            "c_middle",
            "d_lowest"
        ])
        self.assertEqual(
            [item["front_rank"] for item in ranked],
            [0, 0, 1, 2]
        )
        self.assertEqual(
            [item["domination_count"] for item in ranked],
            [0, 0, 2, 3]
        )
        self.assertEqual(
            ranked[0]["metrics"],
            extract_metrics(records[2])
        )

    def test_ranking_rejects_non_measured_records(self):
        mocked = make_record(
            "mocked",
            0.9,
            0.1,
            100.0,
            context=make_execution_context(
                MOCK_TEST,
                MOCKED,
                MOCK_TEST
            )
        )

        self.assertEqual(rank_configurations([mocked]), [])


class TestSelectParetoConfiguration(unittest.TestCase):

    def setUp(self):
        self.records = [
            make_record("a_high", 0.9, 0.1, 400.0),
            make_record("b_middle", 0.7, 0.04, 200.0),
            make_record("c_fastest", 0.5, 0.03, 150.0)
        ]

    def name(self, selected):
        return extract_metrics(selected)["config_id"]

    def test_weights_choose_quality_winner(self):
        selected = select_pareto_configuration(
            self.records,
            objective_weights={
                "quality": 1.0,
                "latency": 0.0,
                "memory": 0.0
            }
        )

        self.assertEqual(self.name(selected), "a_high")

    def test_weights_choose_latency_winner(self):
        selected = select_pareto_configuration(
            self.records,
            objective_weights={"latency": 1.0}
        )

        self.assertEqual(self.name(selected), "c_fastest")

    def test_balanced_weights_choose_knee_like_configuration(self):
        selected = select_pareto_configuration(
            self.records,
            objective_weights={
                "quality": 1.0,
                "latency": 1.0,
                "memory": 1.0
            }
        )

        self.assertEqual(self.name(selected), "b_middle")

    def test_no_weights_uses_knee_point(self):
        records = [
            make_record("a_high", 0.9, 0.1, 400.0),
            make_record("b_middle", 0.8, 0.08, 300.0),
            make_record("c_low", 0.7, 0.06, 200.0)
        ]

        selected = select_pareto_configuration(records)

        self.assertEqual(self.name(selected), "b_middle")

    def test_feasible_filters_are_applied(self):
        selected = select_pareto_configuration(
            self.records,
            objective_weights={"quality": 1.0},
            quality_floor=0.6,
            max_memory_mb=250.0
        )

        self.assertEqual(self.name(selected), "b_middle")

    def test_no_feasible_record_returns_none(self):
        selected = select_pareto_configuration(
            self.records,
            quality_floor=0.99
        )

        self.assertIsNone(selected)

    def test_invalid_weights_raise(self):
        with self.assertRaises(ParetoError):
            select_pareto_configuration(
                self.records,
                objective_weights={"quality": -1.0}
            )
        with self.assertRaises(ParetoError):
            select_pareto_configuration(
                self.records,
                objective_weights={"accuracy": 1.0}
            )

    def test_non_measured_records_are_never_selected(self):
        mocked = make_record(
            "mocked",
            1.0,
            0.01,
            1.0,
            context=make_execution_context(
                MOCK_TEST,
                MOCKED,
                MOCK_TEST
            )
        )

        self.assertIsNone(select_pareto_configuration(
            [mocked],
            objective_weights={"quality": 1.0}
        ))


class TestMeasuredRecordValidation(unittest.TestCase):

    def setUp(self):
        self.valid = make_record("valid", 0.9, 0.1, 100.0)

    def test_valid_record_has_no_reasons(self):
        self.assertEqual(
            validate_measurement_record(self.valid),
            []
        )

        accepted, rejected = build_measured_dataset([self.valid])

        self.assertEqual(accepted, [self.valid])
        self.assertEqual(rejected, [])

    def test_non_dictionary_record_rejected(self):
        self.assertTrue(validate_measurement_record(None))
        accepted, rejected = build_measured_dataset(["not-a-record"])

        self.assertEqual(accepted, [])
        self.assertEqual(rejected[0]["record"], "not-a-record")
        self.assertTrue(rejected[0]["reasons"])

    def test_non_measured_statuses_rejected(self):
        contexts = [
            make_execution_context(MOCK_TEST, MOCKED, MOCK_TEST),
            make_execution_context("", ESTIMATED, ESTIMATED_RESULT),
            make_execution_context("", BLOCKED, LOCAL_CPU_EXECUTION),
            make_execution_context("", FAILED, LOCAL_CPU_EXECUTION),
            make_execution_context(
                "",
                PREPARED_NOT_EXECUTED,
                LOCAL_CPU_EXECUTION
            )
        ]

        for context in contexts:
            with self.subTest(status=context["measurement_status"]):
                record = make_record(
                    "candidate",
                    0.9,
                    0.1,
                    100.0,
                    context=context
                )
                self.assertTrue(validate_measurement_record(record))

                accepted, rejected = build_measured_dataset([record])

                self.assertEqual(accepted, [])
                self.assertEqual(len(rejected), 1)

    def test_failed_completion_is_rejected(self):
        not_completed = dict(self.valid)
        not_completed["status"] = "RUNNING"
        not_successful = dict(self.valid)
        not_successful["success"] = False

        self.assertTrue(validate_measurement_record(not_completed))
        self.assertTrue(validate_measurement_record(not_successful))

    def test_conflicting_labels_rejected(self):
        conflicting_class = dict(self.valid)
        conflicting_class["evidence_label"] = CLOUD_EXECUTION
        conflicting_status = dict(self.valid)
        conflicting_status["measurement_labels"] = [
            "MEASURED_CPU",
            "MOCK_TEST_RESULT"
        ]

        self.assertTrue(
            validate_measurement_record(conflicting_class)
        )
        self.assertTrue(
            validate_measurement_record(conflicting_status)
        )

        accepted, rejected = build_measured_dataset([
            conflicting_class,
            conflicting_status
        ])

        self.assertEqual(accepted, [])
        self.assertEqual(len(rejected), 2)

    def test_missing_metrics_rejected(self):
        record = dict(self.valid)
        record["quality"] = {}
        record["inference"] = {}

        reasons = validate_measurement_record(record)

        self.assertTrue(any("Quality" in reason for reason in reasons))
        self.assertTrue(any("Latency" in reason for reason in reasons))
        self.assertTrue(any("Memory" in reason for reason in reasons))

    def test_non_finite_metrics_rejected(self):
        for field, value in (
            ("quality", float("nan")),
            ("latency_ms", float("inf")),
            ("memory_mb", -1.0)
        ):
            with self.subTest(field=field):
                record = make_record("broken", 0.9, 0.1, 100.0)
                if field == "quality":
                    record["quality"] = {"score": value}
                elif field == "latency_ms":
                    del record["inference"]["elapsed_seconds"]
                    record["metrics"] = {"latency_ms": value}
                else:
                    record["inference"][
                        "peak_sampled_process_ram_mb"
                    ] = value

                self.assertTrue(validate_measurement_record(record))

    def test_cloud_rejected_by_default(self):
        cloud = make_record(
            "cloud",
            0.9,
            0.1,
            100.0,
            context=make_execution_context(
                CLOUD_EXECUTION,
                MEASURED,
                CLOUD_EXECUTION
            )
        )

        self.assertTrue(validate_measurement_record(cloud))

        accepted, rejected = build_measured_dataset([cloud])

        self.assertEqual(accepted, [])
        self.assertEqual(len(rejected), 1)

        self.assertEqual(
            pareto_frontier([self.valid, cloud]),
            [self.valid]
        )

    def test_cloud_explicitly_allowed_and_kept_separate(self):
        cloud = make_record(
            "cloud",
            0.9,
            0.1,
            100.0,
            context=make_execution_context(
                CLOUD_EXECUTION,
                MEASURED,
                CLOUD_EXECUTION
            )
        )

        self.assertEqual(
            validate_measurement_record(
                cloud,
                allowed_execution_classes=(CLOUD_EXECUTION,)
            ),
            []
        )

        accepted, rejected = build_measured_dataset(
            [cloud, self.valid],
            allowed_execution_classes=(CLOUD_EXECUTION,)
        )

        self.assertEqual(accepted, [cloud])
        self.assertEqual(rejected[0]["record"], self.valid)


if __name__ == "__main__":
    unittest.main()
