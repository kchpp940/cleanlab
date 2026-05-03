"""
Contract tests for core IssueManager output consistency.

This module verifies that the output format of the four core issue types
(label, outlier, near_duplicate, data_valuation) remains stable and
backward-compatible.

Key contracts verified for each issue type:
- `is_{issue_name}_issue`: boolean column
- `{issue_name}_score`: numeric column (0-1 range)
- Issue-specific info dict keys
- issue_summary columns (issue_type, score, num_issues)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from .test_output_contracts import OutputContracts


class TestCoreIssueManagers:
    """
    Contract tests for the four core issue managers:
    label, outlier, near_duplicate, data_valuation
    """

    @pytest.fixture
    def contracts(self):
        return OutputContracts()

    @pytest.mark.parametrize("issue_name", ["label", "outlier", "near_duplicate", "data_valuation"])
    def test_issues_dataframe_format(self, lab_with_issues, contracts, issue_name, sample_data):
        """
        Test that the issues DataFrame for each issue type has the correct format.

        Contract:
        - Must have `is_{issue_name}_issue` column (boolean dtype)
        - Must have `{issue_name}_score` column (numeric dtype)
        - Must have correct number of rows (matching num_examples)
        - Scores should be in [0, 1] range
        """
        issues = lab_with_issues.issues
        num_examples = sample_data["N"]

        is_issue_col = f"is_{issue_name}_issue"
        score_col = f"{issue_name}_score"

        assert is_issue_col in issues.columns, f"Missing column: {is_issue_col}"
        assert score_col in issues.columns, f"Missing column: {score_col}"

        assert issues[is_issue_col].dtype.kind == "b", \
            f"Column {is_issue_col} should be boolean, got {issues[is_issue_col].dtype}"

        assert issues[score_col].dtype.kind in {"i", "f"}, \
            f"Column {score_col} should be numeric, got {issues[score_col].dtype}"

        scores = issues[score_col].values
        assert np.all(scores >= 0) and np.all(scores <= 1), \
            f"Scores for {issue_name} should be in [0, 1] range. Min: {scores.min()}, Max: {scores.max()}"

        assert len(issues) == num_examples, \
            f"Expected {num_examples} rows, got {len(issues)}"

    def test_issues_dataframe_full_validation(self, lab_with_issues, contracts, sample_data):
        """
        Test the full issues DataFrame using the OutputContracts validator.
        """
        issues = lab_with_issues.issues
        num_examples = sample_data["N"]

        for issue_name in ["label", "outlier", "near_duplicate", "data_valuation"]:
            cols = [col for col in issues.columns if issue_name in col]
            subset = issues[cols]

            result = contracts.validate_issues_dataframe(subset, issue_name, num_examples)

            assert result["valid"], (
                f"Validation failed for {issue_name} issues: "
                f"errors={result['errors']}, warnings={result['warnings']}"
            )

    def test_issue_summary_format(self, lab_with_issues, contracts):
        """
        Test that the issue_summary DataFrame has the correct format.

        Contract:
        - Must have columns: issue_type, score, num_issues
        - issue_type should be string/object
        - score should be float in [0, 1]
        - num_issues should be non-negative integer
        """
        summary = lab_with_issues.issue_summary
        expected_issue_types = ["label", "outlier", "near_duplicate", "data_valuation"]

        for col in ["issue_type", "score", "num_issues"]:
            assert col in summary.columns, f"Missing column in issue_summary: {col}"

        assert summary["issue_type"].dtype.kind in {"O", "U", "S"}, \
            f"issue_type should be string/object, got {summary['issue_type'].dtype}"

        assert summary["score"].dtype.kind == "f", \
            f"score should be float, got {summary['score'].dtype}"

        assert summary["num_issues"].dtype.kind in {"i", "u"}, \
            f"num_issues should be integer, got {summary['num_issues'].dtype}"

        assert np.all(summary["score"].between(0, 1)), \
            "All scores in issue_summary should be in [0, 1] range"

        assert np.all(summary["num_issues"] >= 0), \
            "num_issues should be non-negative"

        actual_issue_types = set(summary["issue_type"].tolist())
        expected_set = set(expected_issue_types)
        assert expected_set.issubset(actual_issue_types), \
            f"Missing expected issue types: {expected_set - actual_issue_types}"

    def test_issue_summary_full_validation(self, lab_with_issues, contracts):
        """
        Test the full issue_summary DataFrame using the OutputContracts validator.
        """
        summary = lab_with_issues.issue_summary
        expected_issue_types = ["label", "outlier", "near_duplicate", "data_valuation"]

        result = contracts.validate_issue_summary_dataframe(summary, expected_issue_types)

        assert result["valid"], (
            f"Validation failed for issue_summary: "
            f"errors={result['errors']}, warnings={result['warnings']}"
        )

    @pytest.mark.parametrize("issue_name", ["label", "outlier", "near_duplicate", "data_valuation"])
    def test_get_info_format(self, lab_with_issues, contracts, issue_name):
        """
        Test that get_info(issue_name) returns the expected format.

        Contract:
        - Returns a dict with issue-specific keys
        - For label: must have given_label, predicted_label
        - For near_duplicate: must have near_duplicate_sets, nearest_neighbor, distance_to_nearest_neighbor
        """
        info = lab_with_issues.get_info(issue_name)

        assert isinstance(info, dict), f"get_info({issue_name}) should return a dict"

        result = contracts.validate_info_dict(info, issue_name)

        if result["errors"]:
            pytest.fail(
                f"Validation errors for {issue_name} info: {result['errors']}. "
                f"Info keys: {result['info_keys']}"
            )

    def test_label_info_specific_fields(self, lab_with_issues, sample_data):
        """
        Test label issue-specific info fields.

        Contract:
        - given_label and predicted_label should have same length as num_examples
        - Both should be list-like
        """
        info = lab_with_issues.get_info("label")
        num_examples = sample_data["N"]

        assert "given_label" in info, "label info should have 'given_label'"
        assert "predicted_label" in info, "label info should have 'predicted_label'"

        given = info["given_label"]
        predicted = info["predicted_label"]

        assert len(given) == num_examples, \
            f"given_label should have {num_examples} elements, got {len(given)}"
        assert len(predicted) == num_examples, \
            f"predicted_label should have {num_examples} elements, got {len(predicted)}"

        assert hasattr(given, "__iter__"), "given_label should be iterable"
        assert hasattr(predicted, "__iter__"), "predicted_label should be iterable"

    def test_near_duplicate_info_specific_fields(self, lab_with_issues, sample_data):
        """
        Test near_duplicate issue-specific info fields.

        Contract:
        - near_duplicate_sets: list of lists/arrays
        - nearest_neighbor: list of indices
        - distance_to_nearest_neighbor: list of distances
        """
        info = lab_with_issues.get_info("near_duplicate")
        num_examples = sample_data["N"]

        assert "near_duplicate_sets" in info, \
            "near_duplicate info should have 'near_duplicate_sets'"
        assert "nearest_neighbor" in info, \
            "near_duplicate info should have 'nearest_neighbor'"
        assert "distance_to_nearest_neighbor" in info, \
            "near_duplicate info should have 'distance_to_nearest_neighbor'"

        nd_sets = info["near_duplicate_sets"]
        assert isinstance(nd_sets, (list, np.ndarray)), \
            f"near_duplicate_sets should be list/array, got {type(nd_sets)}"

        if len(nd_sets) > 0:
            first_set = nd_sets[0]
            assert isinstance(first_set, (list, np.ndarray, np.ndarray)), \
                f"Each item in near_duplicate_sets should be list/array, got {type(first_set)}"

        nn = info["nearest_neighbor"]
        dnn = info["distance_to_nearest_neighbor"]

        assert len(nn) == num_examples, \
            f"nearest_neighbor should have {num_examples} elements, got {len(nn)}"
        assert len(dnn) == num_examples, \
            f"distance_to_nearest_neighbor should have {num_examples} elements, got {len(dnn)}"

    def test_outlier_info_specific_fields(self, lab_with_issues):
        """
        Test outlier issue-specific info fields.

        Contract:
        - Should have threshold, issue_threshold
        - Should have average_ood_score
        """
        info = lab_with_issues.get_info("outlier")

        assert "threshold" in info, "outlier info should have 'threshold'"
        assert "issue_threshold" in info, "outlier info should have 'issue_threshold'"
        assert "average_ood_score" in info, "outlier info should have 'average_ood_score'"

        assert isinstance(info["threshold"], (int, float, np.number)), \
            f"threshold should be numeric, got {type(info['threshold'])}"
        assert isinstance(info["issue_threshold"], (int, float, np.number)), \
            f"issue_threshold should be numeric, got {type(info['issue_threshold'])}"
        assert isinstance(info["average_ood_score"], (int, float, np.number)), \
            f"average_ood_score should be numeric, got {type(info['average_ood_score'])}"

    def test_data_valuation_info_specific_fields(self, lab_with_issues):
        """
        Test data_valuation issue-specific info fields.

        Contract:
        - Should have num_low_valuation_issues
        - Should have average_data_valuation
        - Should have k, threshold
        """
        info = lab_with_issues.get_info("data_valuation")

        assert "num_low_valuation_issues" in info, \
            "data_valuation info should have 'num_low_valuation_issues'"
        assert "average_data_valuation" in info, \
            "data_valuation info should have 'average_data_valuation'"
        assert "k" in info, "data_valuation info should have 'k'"
        assert "threshold" in info, "data_valuation info should have 'threshold'"

        assert isinstance(info["num_low_valuation_issues"], (int, np.integer)), \
            f"num_low_valuation_issues should be integer, got {type(info['num_low_valuation_issues'])}"
        assert isinstance(info["average_data_valuation"], (int, float, np.number)), \
            f"average_data_valuation should be numeric, got {type(info['average_data_valuation'])}"

    def test_all_info_dicts_accessible(self, lab_with_issues):
        """
        Test that all info dicts are accessible via get_info().
        """
        all_info = lab_with_issues.get_info()
        assert isinstance(all_info, dict)

        for issue_name in ["label", "outlier", "near_duplicate", "data_valuation"]:
            assert issue_name in all_info, f"Missing {issue_name} in get_info()"

    def test_num_issues_consistency(self, lab_with_issues):
        """
        Test that num_issues in issue_summary matches count in issues DataFrame.

        Contract:
        - issue_summary['num_issues'] should equal sum(is_{issue}_issue)
        """
        summary = lab_with_issues.issue_summary
        issues = lab_with_issues.issues

        for _, row in summary.iterrows():
            issue_type = row["issue_type"]
            num_issues_summary = row["num_issues"]

            is_issue_col = f"is_{issue_type}_issue"
            if is_issue_col in issues.columns:
                num_issues_actual = int(issues[is_issue_col].sum())
                assert num_issues_summary == num_issues_actual, (
                    f"num_issues mismatch for {issue_type}: "
                    f"summary={num_issues_summary}, actual={num_issues_actual}"
                )

    def test_score_consistency(self, lab_with_issues):
        """
        Test that score in issue_summary is consistent with issues DataFrame.

        Contract:
        - For most issue types: issue_summary['score'] should be the mean of {issue}_score
        - For label issue: summary score uses 'overall_label_health_score' which is a
          different metric (based on confident learning / joint distribution) rather than
          the simple mean of label_score. This is intentional design.
        """
        summary = lab_with_issues.issue_summary
        issues = lab_with_issues.issues

        for _, row in summary.iterrows():
            issue_type = row["issue_type"]
            score_summary = row["score"]

            score_col = f"{issue_type}_score"
            if score_col in issues.columns:
                if issue_type == "label":
                    continue

                score_mean = issues[score_col].mean()
                assert np.isclose(score_summary, score_mean, rtol=1e-9), (
                    f"score mismatch for {issue_type}: "
                    f"summary={score_summary}, mean={score_mean}"
                )
