import math
import unittest

from engine.workload import (
    TASK_CLASSES,
    TASK_CLASS_CONSTRAINT_HEAVY,
    TASK_CLASS_INSTRUCTION_FOLLOWING,
    TASK_CLASS_LONG_CONTEXT,
    TASK_CLASS_SHORT_FACTUAL,
    WORKLOAD_SCHEMA_VERSION,
    WorkloadValidationError,
    classify_workload,
    configuration_score,
    estimate_tokens,
    extract_features,
    filter_configurations,
    normalize_workload,
    select_configuration,
    select_configurations
)


def make_configuration(name, context_size, max_tokens, threads):
    return {
        "name": name,
        "generation_settings": {
            "context_size": context_size,
            "max_tokens": max_tokens
        },
        "runtime_settings": {
            "threads": threads
        }
    }


class TestWorkloadSchema(unittest.TestCase):

    def test_schema_constants(self):
        self.assertEqual(WORKLOAD_SCHEMA_VERSION, "1.0")
        self.assertEqual(len(TASK_CLASSES), 4)
        self.assertEqual(
            TASK_CLASSES,
            frozenset({
                TASK_CLASS_SHORT_FACTUAL,
                TASK_CLASS_INSTRUCTION_FOLLOWING,
                TASK_CLASS_CONSTRAINT_HEAVY,
                TASK_CLASS_LONG_CONTEXT
            })
        )

    def test_invalid_schema_cases(self):
        invalid_workloads = [
            None,
            [],
            {"workload_id": " ", "prompt": "valid"},
            {"workload_id": "id", "prompt": " "},
            {"workload_id": "id", "prompt": "valid", "task_class": "bad"},
            {
                "workload_id": "id",
                "prompt": "valid",
                "prompt_length_estimate": True
            },
            {
                "workload_id": "id",
                "prompt": "valid",
                "prompt_length_estimate": -1
            },
            {
                "workload_id": "id",
                "prompt": "valid",
                "context_requirements": False
            },
            {
                "workload_id": "id",
                "prompt": "valid",
                "context_requirements": -1
            },
            {
                "workload_id": "id",
                "prompt": "valid",
                "latency_budget_ms": True
            },
            {
                "workload_id": "id",
                "prompt": "valid",
                "latency_budget_ms": 0
            },
            {
                "workload_id": "id",
                "prompt": "valid",
                "latency_budget_ms": math.inf
            },
            {
                "workload_id": "id",
                "prompt": "valid",
                "latency_budget_ms": math.nan
            },
            {
                "workload_id": "id",
                "prompt": "valid",
                "max_output_tokens": True
            },
            {
                "workload_id": "id",
                "prompt": "valid",
                "max_output_tokens": 0
            },
            {
                "workload_id": "id",
                "prompt": "valid",
                "required_terms": "term"
            },
            {
                "workload_id": "id",
                "prompt": "valid",
                "forbidden_terms": [1]
            },
            {
                "workload_id": "id",
                "prompt": "valid",
                "metadata": []
            }
        ]

        for workload in invalid_workloads:
            with self.subTest(workload=workload):
                with self.assertRaises(WorkloadValidationError):
                    normalize_workload(workload)

    def test_normalization_defaults_and_copies(self):
        source = {
            "workload_id": "w1",
            "prompt": "abc",
            "required_terms": ["alpha"],
            "metadata": {"source": "test"},
            "unknown_key": "ignored"
        }
        result = normalize_workload(source)

        self.assertEqual(
            set(result),
            {
                "workload_id",
                "prompt",
                "task_class",
                "prompt_length_estimate",
                "context_requirements",
                "latency_budget_ms",
                "max_output_tokens",
                "required_terms",
                "forbidden_terms",
                "metadata"
            }
        )
        self.assertIsNone(result["task_class"])
        self.assertEqual(result["prompt_length_estimate"], 3)
        self.assertIsNone(result["context_requirements"])
        self.assertIsNone(result["latency_budget_ms"])
        self.assertIsNone(result["max_output_tokens"])
        self.assertEqual(result["required_terms"], ["alpha"])
        self.assertEqual(result["forbidden_terms"], [])
        self.assertEqual(result["metadata"], {"source": "test"})
        self.assertNotIn("unknown_key", result)

        result["required_terms"].append("beta")
        result["metadata"]["source"] = "changed"
        self.assertEqual(source["required_terms"], ["alpha"])
        self.assertEqual(source["metadata"], {"source": "test"})


class TestWorkloadFeatures(unittest.TestCase):

    def test_estimate_tokens(self):
        self.assertEqual(estimate_tokens(None), 0)
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("a"), 1)
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertEqual(estimate_tokens("abcde"), 2)
        self.assertEqual(estimate_tokens("   "), 1)

    def test_extract_features_defaults(self):
        features = extract_features({
            "workload_id": "f1",
            "prompt": "Rain?"
        })
        prompt_tokens = estimate_tokens("Rain?")

        self.assertEqual(
            set(features),
            {
                "workload_id",
                "prompt",
                "task_class",
                "prompt_chars",
                "word_count",
                "line_count",
                "estimated_prompt_tokens",
                "context_requirement_tokens",
                "required_terms_count",
                "forbidden_terms_count",
                "constraint_count",
                "latency_budget_ms",
                "max_output_tokens",
                "complexity_score"
            }
        )
        self.assertEqual(features["latency_budget_ms"], 10000.0)
        self.assertEqual(features["max_output_tokens"], 128)
        self.assertEqual(features["context_requirement_tokens"], prompt_tokens)
        self.assertEqual(
            features["complexity_score"],
            round(prompt_tokens * 0.01 + 0.05, 6)
        )

    def test_extract_features_values(self):
        prompt = "Summarize this.\nMust be concise.\n- item"
        workload = {
            "workload_id": "f2",
            "prompt": prompt,
            "required_terms": ["alpha"],
            "forbidden_terms": ["beta"],
            "context_requirements": 10,
            "latency_budget_ms": 250,
            "max_output_tokens": 64
        }
        features = extract_features(workload)
        prompt_tokens = estimate_tokens(prompt)
        expected_terms = (
            features["required_terms_count"]
            + features["forbidden_terms_count"]
        )

        self.assertEqual(features["prompt_chars"], len(prompt))
        self.assertEqual(features["word_count"], len(prompt.split()))
        self.assertEqual(features["line_count"], prompt.count("\n") + 1)
        self.assertEqual(features["estimated_prompt_tokens"], prompt_tokens)
        self.assertEqual(
            features["context_requirement_tokens"],
            max(10, prompt_tokens)
        )
        self.assertEqual(features["required_terms_count"], 1)
        self.assertEqual(features["forbidden_terms_count"], 1)
        self.assertEqual(features["constraint_count"], 2)
        self.assertEqual(features["latency_budget_ms"], 250)
        self.assertEqual(features["max_output_tokens"], 64)
        self.assertEqual(
            features["complexity_score"],
            round(
                prompt_tokens * 0.01
                + features["constraint_count"] * 0.5
                + expected_terms * 0.25
                + features["line_count"] * 0.05,
                6
            )
        )


class TestWorkloadClassifier(unittest.TestCase):

    def test_explicit_classification(self):
        for task_class in TASK_CLASSES:
            with self.subTest(task_class=task_class):
                result = classify_workload({
                    "workload_id": "explicit",
                    "prompt": "Where is Paris?",
                    "task_class": task_class
                })
                self.assertEqual(result, task_class)

    def test_heuristic_classification_for_all_classes(self):
        cases = [
            (
                TASK_CLASS_LONG_CONTEXT,
                {"context_requirements": 800}
            ),
            (
                TASK_CLASS_CONSTRAINT_HEAVY,
                {"required_terms": ["alpha", "beta"]}
            ),
            (
                TASK_CLASS_INSTRUCTION_FOLLOWING,
                {}
            ),
            (
                TASK_CLASS_SHORT_FACTUAL,
                {}
            )
        ]
        prompts = [
            "Provide details.",
            "only exactly must",
            "Summarize the report.",
            "Capital of France?"
        ]

        for expected_class, extra in cases:
            prompt = prompts.pop(0)
            with self.subTest(expected_class=expected_class):
                workload = {
                    "workload_id": "heuristic",
                    "prompt": prompt
                }
                workload.update(extra)
                self.assertEqual(classify_workload(workload), expected_class)

    def test_classification_priority(self):
        long_and_constrained = {
            "workload_id": "priority",
            "prompt": "Summarize with only exactly must.",
            "required_terms": ["alpha", "beta"],
            "context_requirements": 768
        }
        constrained_and_instruction = {
            "workload_id": "priority",
            "prompt": "Summarize with only exactly.",
            "required_terms": ["alpha", "beta"]
        }

        self.assertEqual(
            classify_workload(long_and_constrained),
            TASK_CLASS_LONG_CONTEXT
        )
        self.assertEqual(
            classify_workload(constrained_and_instruction),
            TASK_CLASS_CONSTRAINT_HEAVY
        )


class TestWorkloadSelector(unittest.TestCase):

    def setUp(self):
        self.workload = {
            "workload_id": "selector",
            "prompt": "What is the capital of France?",
            "max_output_tokens": 128
        }

    def test_configuration_score_prefers_requirements_and_threads(self):
        small = make_configuration("small", 64, 128, 2)
        good = make_configuration("good", 128, 128, 2)
        wrong_threads = make_configuration("wrong_threads", 128, 128, 8)

        self.assertLess(
            configuration_score(self.workload, small),
            configuration_score(self.workload, good)
        )
        self.assertLess(
            configuration_score(self.workload, wrong_threads),
            configuration_score(self.workload, good)
        )

    def test_configuration_score_prefers_lower_sizes(self):
        compact = make_configuration("compact", 128, 128, 2)
        roomy = make_configuration("roomy", 512, 256, 2)

        self.assertGreater(
            configuration_score(self.workload, compact),
            configuration_score(self.workload, roomy)
        )

    def test_filter_configurations(self):
        infeasible = make_configuration("infeasible", 64, 64, 2)
        first = make_configuration("first", 128, 256, 2)
        second = make_configuration("second", 256, 128, 2)
        configurations = [infeasible, first, second]

        self.assertEqual(
            filter_configurations(self.workload, configurations),
            [first, second]
        )

    def test_filter_configurations_fallback_by_deficit(self):
        workload = {
            "workload_id": "selector",
            "prompt": "What is the capital of France?",
            "max_output_tokens": 1000
        }
        tiny = make_configuration("tiny", 64, 64, 2)
        medium = make_configuration("medium", 512, 128, 2)

        self.assertEqual(
            filter_configurations(workload, [tiny, medium]),
            [medium, tiny]
        )

    def test_select_configurations_tie_break(self):
        configurations = [
            make_configuration("b", 256, 128, 2),
            make_configuration("a", 256, 128, 2),
            make_configuration("c", 256, 128, 2),
            make_configuration("a", 256, 128, 2)
        ]
        selected = select_configurations(self.workload, configurations)

        self.assertEqual(
            [item["name"] for item in selected],
            ["a", "a", "b", "c"]
        )
        self.assertIs(selected[0], configurations[1])
        self.assertIs(selected[1], configurations[3])

    def test_select_configuration_returns_first_or_none(self):
        small = make_configuration("small", 64, 128, 2)
        good = make_configuration("good", 128, 128, 2)
        self.assertIs(
            select_configuration(self.workload, [small, good]),
            good
        )
        self.assertIsNone(
            select_configuration(self.workload, [])
        )

    def test_maximum_candidates_validation(self):
        configurations = [
            make_configuration("a", 256, 128, 2),
            make_configuration("b", 256, 128, 2)
        ]
        selected = select_configurations(
            self.workload,
            configurations,
            maximum_candidates=1
        )
        self.assertEqual(len(selected), 1)

        for invalid in [0, -1, True, 1.5, "2", []]:
            with self.subTest(invalid=invalid):
                with self.assertRaises(WorkloadValidationError):
                    select_configurations(
                        self.workload,
                        configurations,
                        maximum_candidates=invalid
                    )

    def test_invalid_configuration(self):
        with self.assertRaises(WorkloadValidationError):
            configuration_score(self.workload, "bad")
        with self.assertRaises(WorkloadValidationError):
            select_configurations(self.workload, ["bad"])


if __name__ == "__main__":
    unittest.main()
