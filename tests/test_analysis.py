import math
import unittest

from engine.analysis import (
    CohortError,
    StatisticsError,
    bootstrap_ci,
    classify_cohort,
    mean,
    median,
    paired_effect_size,
    percentile,
    require_measurement,
    stdev,
    summarize_named_metrics,
    summarize_values,
    validate_cohort
)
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


class TestPercentile(unittest.TestCase):

    def test_linear_interpolation(self):
        values = [4, 1, 3, 2]

        self.assertEqual(percentile(values, 0), 1.0)
        self.assertEqual(percentile(values, 25), 1.75)
        self.assertEqual(percentile(values, 50), 2.5)
        self.assertEqual(percentile(values, 100), 4.0)

    def test_empty_returns_none(self):
        self.assertIsNone(percentile([], 50))

    def test_invalid_arguments_raise(self):
        for value in (-1, 101, True, float("nan"), float("inf"), "50"):
            with self.subTest(percentile=value):
                with self.assertRaises(StatisticsError):
                    percentile([1, 2, 3], value)

        for values in ([1, True], [1, float("nan")], [1, float("inf")], [1, "2"]):
            with self.subTest(values=values):
                with self.assertRaises(StatisticsError):
                    percentile(values, 50)


class TestCentralTendency(unittest.TestCase):

    def test_mean_edges(self):
        self.assertEqual(mean([1, 2, 3, 4]), 2.5)
        self.assertIsNone(mean([]))

    def test_median_edges(self):
        self.assertEqual(median([3, 1, 2]), 2.0)
        self.assertEqual(median([4, 1, 3, 2]), 2.5)
        self.assertIsNone(median([]))

    def test_stdev_edges(self):
        values = [1, 2, 3, 4]

        self.assertAlmostEqual(stdev(values), math.sqrt(5.0 / 3.0))
        self.assertAlmostEqual(stdev(values, sample=False), math.sqrt(1.25))
        self.assertIsNone(stdev([7]))
        self.assertEqual(stdev([7], sample=False), 0.0)
        self.assertIsNone(stdev([]))

    def test_invalid_values_raise(self):
        with self.assertRaises(StatisticsError):
            mean([1, False])
        with self.assertRaises(StatisticsError):
            median([1, float("nan")])
        with self.assertRaises(StatisticsError):
            stdev([1, float("inf")])


class TestBootstrap(unittest.TestCase):

    def test_same_seed_is_deterministic(self):
        values = [10, 12, 11, 13, 14, 9]

        first = bootstrap_ci(values, samples=100, seed=17)
        second = bootstrap_ci(values, samples=100, seed=17)

        self.assertEqual(first, second)
        self.assertLessEqual(first[0], first[1])
        self.assertLessEqual(first[0], mean(values))
        self.assertGreaterEqual(first[1], mean(values))

    def test_single_value_interval_is_degenerate(self):
        self.assertEqual(
            bootstrap_ci([5], samples=20, seed=3),
            (5.0, 5.0)
        )

    def test_empty_returns_none(self):
        self.assertIsNone(bootstrap_ci([]))

    def test_invalid_arguments_raise(self):
        values = [1, 2, 3]

        for samples in (9, 10.0, True, -1):
            with self.subTest(samples=samples):
                with self.assertRaises(StatisticsError):
                    bootstrap_ci(values, samples=samples)

        for confidence in (0, 1, -0.1, 1.1, True, float("nan")):
            with self.subTest(confidence=confidence):
                with self.assertRaises(StatisticsError):
                    bootstrap_ci(values, confidence=confidence)

        with self.assertRaises(StatisticsError):
            bootstrap_ci([1, float("inf")])


class TestPairedEffectSize(unittest.TestCase):

    def test_positive_effect(self):
        effect = paired_effect_size(
            [1, 2, 3, 4],
            [2, 4, 6, 8]
        )

        self.assertAlmostEqual(effect, 2.5 / math.sqrt(5.0 / 3.0))

    def test_negative_effect(self):
        effect = paired_effect_size(
            [2, 4, 6, 8],
            [1, 2, 3, 4]
        )

        self.assertAlmostEqual(effect, -2.5 / math.sqrt(5.0 / 3.0))

    def test_zero_spread_and_short_pairs(self):
        self.assertIsNone(paired_effect_size([1, 2], [3, 4]))
        self.assertIsNone(paired_effect_size([1], [2]))

    def test_invalid_pairs_raise(self):
        with self.assertRaises(StatisticsError):
            paired_effect_size([1, 2, 3], [1, 2])
        with self.assertRaises(StatisticsError):
            paired_effect_size([1, 2], [3, False])


class TestSummaries(unittest.TestCase):

    def test_summarize_values(self):
        summary = summarize_values([1, 2, 3, 4, 5])

        self.assertEqual(set(summary), {
            "count",
            "mean",
            "median",
            "stdev",
            "min",
            "max",
            "p50",
            "p95",
            "bootstrap_ci_low",
            "bootstrap_ci_high"
        })
        self.assertEqual(summary["count"], 5)
        self.assertEqual(summary["mean"], 3.0)
        self.assertEqual(summary["median"], 3.0)
        self.assertAlmostEqual(summary["stdev"], math.sqrt(2.5))
        self.assertEqual(summary["min"], 1)
        self.assertEqual(summary["max"], 5)
        self.assertEqual(summary["p50"], 3.0)
        self.assertEqual(summary["p95"], 4.8)
        self.assertIsNotNone(summary["bootstrap_ci_low"])
        self.assertIsNotNone(summary["bootstrap_ci_high"])

    def test_summarize_empty_values(self):
        summary = summarize_values([])

        self.assertEqual(summary["count"], 0)
        for key, value in summary.items():
            if key != "count":
                self.assertIsNone(value)

    def test_summarize_named_metrics(self):
        summaries = summarize_named_metrics({
            "latency_ms": [10, 20, 30],
            "quality": [0.8, 0.9, 0.7]
        })

        self.assertEqual(set(summaries), {"latency_ms", "quality"})
        self.assertEqual(summaries["latency_ms"]["count"], 3)
        self.assertEqual(summaries["latency_ms"]["median"], 20.0)
        self.assertEqual(summaries["quality"]["max"], 0.9)

        with self.assertRaises(StatisticsError):
            summarize_named_metrics([1, 2, 3])


def make_record(context):
    record = dict(context)
    record.update({
        "success": True,
        "status": "COMPLETED"
    })
    return record


def measured_local_record():
    return make_record(make_execution_context(
        LOCAL_CPU_EXECUTION,
        MEASURED,
        LOCAL_CPU_EXECUTION
    ))


def measured_cloud_record():
    return make_record(make_execution_context(
        CLOUD_EXECUTION,
        MEASURED,
        CLOUD_EXECUTION
    ))


def mock_record():
    return make_record(make_execution_context(
        MOCK_TEST,
        MOCKED,
        MOCK_TEST
    ))


def estimated_record():
    return make_record(make_execution_context(
        "",
        ESTIMATED,
        ESTIMATED_RESULT
    ))


class TestCohortClassification(unittest.TestCase):

    def test_empty(self):
        self.assertEqual(classify_cohort([]), "EMPTY")

        validation = validate_cohort([])
        self.assertFalse(validation["valid"])
        self.assertTrue(validation["reasons"])
        self.assertFalse(validation["measured"])

    def test_measured_local(self):
        self.assertEqual(classify_cohort([measured_local_record()]), "MEASURED_LOCAL")

        validation = validate_cohort([measured_local_record()])
        self.assertTrue(validation["valid"])
        self.assertEqual(validation["reasons"], [])
        self.assertEqual(validation["execution_class"], LOCAL_CPU_EXECUTION)
        self.assertEqual(validation["measurement_status"], MEASURED)
        self.assertEqual(validation["claim_class"], "MEASURED_LOCAL")
        self.assertTrue(validation["measured"])

    def test_measured_cloud(self):
        self.assertEqual(classify_cohort([measured_cloud_record()]), "MEASURED_CLOUD")

        validation = validate_cohort([measured_cloud_record()])
        self.assertTrue(validation["valid"])
        self.assertEqual(validation["execution_class"], CLOUD_EXECUTION)
        self.assertEqual(validation["claim_class"], "MEASURED_CLOUD")
        self.assertTrue(validation["measured"])

    def test_mock(self):
        self.assertEqual(classify_cohort([mock_record()]), MOCK_TEST)

        validation = validate_cohort([mock_record()])
        self.assertTrue(validation["valid"])
        self.assertEqual(validation["execution_class"], MOCK_TEST)
        self.assertEqual(validation["measurement_status"], MOCKED)
        self.assertEqual(validation["claim_class"], MOCK_TEST)
        self.assertFalse(validation["measured"])

    def test_estimated(self):
        self.assertEqual(classify_cohort([estimated_record()]), ESTIMATED_RESULT)

        validation = validate_cohort([estimated_record()])
        self.assertTrue(validation["valid"])
        self.assertEqual(validation["execution_class"], ESTIMATED_RESULT)
        self.assertEqual(validation["measurement_status"], ESTIMATED)
        self.assertEqual(validation["claim_class"], ESTIMATED_RESULT)
        self.assertFalse(validation["measured"])

    def test_mixed_classes_and_statuses(self):
        combinations = [
            [measured_local_record(), measured_cloud_record()],
            [measured_local_record(), mock_record()],
            [mock_record(), estimated_record()]
        ]

        for records in combinations:
            with self.subTest(records=len(records)):
                self.assertEqual(classify_cohort(records), "MIXED_INVALID")
                self.assertFalse(validate_cohort(records)["valid"])

    def test_label_conflicts(self):
        conflicting_class = measured_local_record()
        conflicting_class["evidence_label"] = CLOUD_EXECUTION

        conflicting_status = measured_local_record()
        conflicting_status["measurement_labels"] = [
            "MEASURED_CPU",
            "MOCK_TEST_RESULT"
        ]

        for record in (conflicting_class, conflicting_status):
            with self.subTest(record=record):
                self.assertEqual(classify_cohort([record]), "MIXED_INVALID")
                self.assertTrue(validate_cohort([record])["reasons"])

    def test_failed_blocked_and_prepared(self):
        statuses = (FAILED, BLOCKED, PREPARED_NOT_EXECUTED)

        for status in statuses:
            with self.subTest(status=status):
                record = make_record(make_execution_context(
                    "",
                    status,
                    LOCAL_CPU_EXECUTION
                ))
                self.assertEqual(classify_cohort([record]), "MIXED_INVALID")
                self.assertFalse(validate_cohort([record])["valid"])

    def test_negative_record_state_is_invalid(self):
        failed_success = measured_local_record()
        failed_success["success"] = False
        failed_status = measured_local_record()
        failed_status["status"] = "FAILED"

        for record in (failed_success, failed_status):
            with self.subTest(record=record):
                self.assertEqual(classify_cohort([record]), "MIXED_INVALID")


class TestRequireMeasurement(unittest.TestCase):

    def test_accepts_measured_cohort(self):
        records = [measured_local_record()]

        self.assertEqual(require_measurement(records), records)

        cloud = [measured_cloud_record()]
        self.assertEqual(
            require_measurement(cloud, execution_class=CLOUD_EXECUTION),
            cloud
        )

    def test_rejects_non_measured_cohorts(self):
        cohorts = [
            [mock_record()],
            [estimated_record()],
            [],
            [measured_local_record(), measured_cloud_record()]
        ]

        for records in cohorts:
            with self.subTest(records=len(records)):
                with self.assertRaises(CohortError):
                    require_measurement(records)

    def test_rejects_execution_class_mismatch(self):
        with self.assertRaises(CohortError):
            require_measurement(
                [measured_cloud_record()],
                execution_class=LOCAL_CPU_EXECUTION
            )


if __name__ == "__main__":
    unittest.main()
