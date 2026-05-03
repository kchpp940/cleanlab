"""
Contract tests for DataIssues methods: get_issues, get_info, get_issue_summary.

This module verifies that the public API methods for accessing issue detection
results remain stable and backward-compatible.

Key contracts verified:
- get_issues(issue_name): returns DataFrame with core columns + issue-specific columns
- get_issues(): returns full issues DataFrame
- get_info(issue_name): returns dict with issue-specific info
- get_info(): returns full info dict
- get_issue_summary(issue_name): returns DataFrame subset
- get_issue_summary(): returns full issue_summary DataFrame

For specific issue types:
- label: get_issues includes given_label, predicted_label
- near_duplicate: get_issues includes near_duplicate_sets, distance_to_nearest_neighbor
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from .test_output_contracts import OutputContracts


class TestDataIssuesMethods:
    """
    Contract tests for DataIssues public API methods.
    """

    @pytest.fixture
    def contracts(self):
        return OutputContracts()

    def test_get_issues_returns_dataframe(self, lab_with_issues):
        """
        Test that get_issues() returns a DataFrame.

        Contract:
        - get_issues() without arguments returns the full issues DataFrame
        """
        issues = lab_with_issues.get_issues()
        assert isinstance(issues, pd.DataFrame), "get_issues() should return a DataFrame"
        assert len(issues) > 0, "get_issues() should not return empty DataFrame after find_issues"

    def test_get_issues_with_issue_name_returns_subset(self, lab_with_issues):
        """
        Test that get_issues(issue_name) returns a subset of columns.

        Contract:
        - get_issues(issue_name) returns only columns related to that issue type
        - Should include is_{issue}_issue and {issue}_score columns
        """
        for issue_name in ["label", "outlier", "near_duplicate", "data_valuation"]:
            issues = lab_with_issues.get_issues(issue_name)
            assert isinstance(issues, pd.DataFrame)

            expected_cols = [f"is_{issue_name}_issue", f"{issue_name}_score"]
            for col in expected_cols:
                assert col in issues.columns, f"Missing column: {col}"

            unexpected_cols = [
                col for col in issues.columns
                if any(other in col for other in ["label", "outlier", "near_duplicate", "data_valuation"]
                   if other != issue_name)
            ]
            assert len(unexpected_cols) == 0, (
                f"get_issues({issue_name}) should not include columns from other issue types: "
                f"{unexpected_cols}"
            )

    def test_get_issues_label_extra_columns(self, lab_with_issues):
        """
        Test that get_issues("label") includes given_label and predicted_label.

        Contract:
        - get_issues("label") should include given_label and predicted_label columns
        - These columns should be populated from the info dict
        """
        issues = lab_with_issues.get_issues("label")

        assert "given_label" in issues.columns, \
            "get_issues('label') should include 'given_label' column"
        assert "predicted_label" in issues.columns, \
            "get_issues('label') should include 'predicted_label' column"

        assert len(issues["given_label"].dropna()) == len(issues), \
            "given_label should not have NaN values"
        assert len(issues["predicted_label"].dropna()) == len(issues), \
            "predicted_label should not have NaN values"

    def test_get_issues_near_duplicate_extra_columns(self, lab_with_issues):
        """
        Test that get_issues("near_duplicate") includes extra columns.

        Contract:
        - get_issues("near_duplicate") should include near_duplicate_sets and/or
          distance_to_nearest_neighbor columns when available
        """
        issues = lab_with_issues.get_issues("near_duplicate")

        info = lab_with_issues.get_info("near_duplicate")
        expected_extra_cols = []
        if info.get("near_duplicate_sets") is not None:
            expected_extra_cols.append("near_duplicate_sets")
        if info.get("distance_to_nearest_neighbor") is not None:
            expected_extra_cols.append("distance_to_nearest_neighbor")

        for col in expected_extra_cols:
            assert col in issues.columns, f"get_issues('near_duplicate') should include '{col}' column"

    def test_get_issue_summary_returns_dataframe(self, lab_with_issues):
        """
        Test that get_issue_summary() returns a DataFrame.

        Contract:
        - get_issue_summary() without arguments returns the full issue_summary DataFrame
        - Should have columns: issue_type, score, num_issues
        """
        summary = lab_with_issues.get_issue_summary()
        assert isinstance(summary, pd.DataFrame)

        for col in ["issue_type", "score", "num_issues"]:
            assert col in summary.columns, f"Missing column in issue_summary: {col}"

    def test_get_issue_summary_with_issue_name(self, lab_with_issues):
        """
        Test that get_issue_summary(issue_name) returns a single row.

        Contract:
        - get_issue_summary(issue_name) returns DataFrame with single row for that issue
        - Should have reset index (starts at 0)
        """
        for issue_name in ["label", "outlier", "near_duplicate", "data_valuation"]:
            summary = lab_with_issues.get_issue_summary(issue_name)
            assert isinstance(summary, pd.DataFrame)
            assert len(summary) == 1, f"get_issue_summary('{issue_name}') should return 1 row"
            assert list(summary.index) == [0], "Index should be reset to 0"

            assert summary["issue_type"].iloc[0] == issue_name, (
                f"issue_type should be '{issue_name}', got {summary['issue_type'].iloc[0]}"
            )

    def test_get_issue_summary_invalid_issue_name_raises(self, lab_with_issues):
        """
        Test that get_issue_summary with invalid issue_name raises ValueError.

        Contract:
        - Calling get_issue_summary with non-existent issue_name should raise ValueError
        """
        with pytest.raises(ValueError) as exc_info:
            lab_with_issues.get_issue_summary("nonexistent_issue")

        assert "not found" in str(exc_info.value).lower() or \
               "issue type" in str(exc_info.value).lower()

    def test_get_issues_invalid_issue_name_raises(self, lab_with_issues):
        """
        Test that get_issues with invalid issue_name raises ValueError.

        Contract:
        - Calling get_issues with non-existent issue_name should raise ValueError
        """
        with pytest.raises(ValueError) as exc_info:
            lab_with_issues.get_issues("nonexistent_issue")

        error_msg = str(exc_info.value).lower()
        assert "no columns" in error_msg or "not found" in error_msg or "issue type" in error_msg

    def test_get_info_returns_dict(self, lab_with_issues):
        """
        Test that get_info() returns a dict.

        Contract:
        - get_info() without arguments returns the full info dict
        - Should include 'statistics' key
        - Should include keys for each issue type that was run
        """
        info = lab_with_issues.get_info()
        assert isinstance(info, dict)

        assert "statistics" in info, "get_info() should include 'statistics' key"

        for issue_name in ["label", "outlier", "near_duplicate", "data_valuation"]:
            assert issue_name in info, f"get_info() should include '{issue_name}' key"

    def test_get_info_with_issue_name(self, lab_with_issues):
        """
        Test that get_info(issue_name) returns issue-specific info.

        Contract:
        - get_info(issue_name) returns only the info for that issue type
        - Should not include other issue types as top-level keys
        - Note: Some IssueManagers may include 'statistics' as an internal
          nested key for storing shared statistics like knn_graph
        """
        for issue_name in ["label", "outlier", "near_duplicate", "data_valuation"]:
            info = lab_with_issues.get_info(issue_name)
            assert isinstance(info, dict)

            for other_issue in ["label", "outlier", "near_duplicate", "data_valuation"]:
                if other_issue != issue_name:
                    assert other_issue not in info, (
                        f"get_info('{issue_name}') should not include '{other_issue}'"
                    )

    def test_get_info_invalid_issue_name_raises(self, lab_with_issues):
        """
        Test that get_info with invalid issue_name raises ValueError.

        Contract:
        - Calling get_info with non-existent issue_name should raise ValueError
        """
        with pytest.raises(ValueError) as exc_info:
            lab_with_issues.get_info("nonexistent_issue")

        assert "not found" in str(exc_info.value).lower()

    def test_statistics_info_health_score(self, lab_with_issues):
        """
        Test that statistics info includes health_score after find_issues.

        Contract:
        - After find_issues(), info["statistics"]["health_score"] should be set
        - It should be a float in [0, 1] range
        """
        info = lab_with_issues.get_info()
        stats = info["statistics"]

        assert "health_score" in stats, "statistics should include 'health_score' after find_issues"
        health_score = stats["health_score"]

        assert isinstance(health_score, (int, float, np.number)), \
            f"health_score should be numeric, got {type(health_score)}"
        assert 0 <= health_score <= 1, \
            f"health_score should be in [0, 1], got {health_score}"

    def test_get_issues_columns_order_independence(self, lab_with_issues):
        """
        Test that get_issues works regardless of column order.

        Contract:
        - get_issues should find columns by name, not by position
        """
        issues = lab_with_issues.get_issues("label")

        is_issue_col = f"is_label_issue"
        score_col = f"label_score"

        assert is_issue_col in issues.columns
        assert score_col in issues.columns

        assert issues[is_issue_col].dtype.kind == "b"
        assert issues[score_col].dtype.kind in {"i", "f"}

    def test_issues_property_equals_get_issues(self, lab_with_issues):
        """
        Test that lab.issues property equals lab.get_issues().

        Contract:
        - The issues property should be equivalent to get_issues()
        """
        issues_from_property = lab_with_issues.issues
        issues_from_method = lab_with_issues.get_issues()

        pd.testing.assert_frame_equal(
            issues_from_property,
            issues_from_method,
            check_dtype=True,
            check_categorical=True,
        )

    def test_issue_summary_property_equals_get_issue_summary(self, lab_with_issues):
        """
        Test that lab.issue_summary property equals lab.get_issue_summary().

        Contract:
        - The issue_summary property should be equivalent to get_issue_summary()
        """
        summary_from_property = lab_with_issues.issue_summary
        summary_from_method = lab_with_issues.get_issue_summary()

        pd.testing.assert_frame_equal(
            summary_from_property,
            summary_from_method,
            check_dtype=True,
            check_categorical=True,
        )

    def test_info_property_equals_get_info(self, lab_with_issues):
        """
        Test that lab.info property equals lab.get_info().

        Contract:
        - The info property should be equivalent to get_info()
        """
        info_from_property = lab_with_issues.info
        info_from_method = lab_with_issues.get_info()

        assert info_from_property.keys() == info_from_method.keys()

        for key in info_from_property:
            if isinstance(info_from_property[key], pd.DataFrame):
                pd.testing.assert_frame_equal(
                    info_from_property[key],
                    info_from_method[key],
                )
            elif isinstance(info_from_property[key], np.ndarray):
                np.testing.assert_array_equal(
                    info_from_property[key],
                    info_from_method[key],
                )
