"""
Contract tests for Datalab output format consistency.

This module defines the expected output schemas/contracts for Datalab's
issue detection results and verifies that all output formats remain stable.

Key contracts verified:
- `is_{issue_name}_issue`: boolean column indicating if an example has the issue
- `{issue_name}_score`: numeric score (0-1) indicating issue severity
- `issue_summary`: DataFrame with columns [issue_type, score, num_issues]
- `health_score`: computed as mean of issue_summary['score']
"""

from __future__ import annotations

from typing import Any, Dict, List, Set

import numpy as np
import pandas as pd
import pytest


class OutputContracts:
    """
    Defines the expected output contracts for Datalab issue detection.

    This class serves as the single source of truth for what output formats
    should be considered stable and backward-compatible.
    """

    CORE_ISSUE_TYPES = ["label", "outlier", "near_duplicate", "data_valuation"]

    ISSUES_DF_REQUIRED_COLUMNS_PER_ISSUE = {
        "is_{issue_name}_issue": bool,
        "{issue_name}_score": (int, float, np.floating, np.integer),
    }

    ISSUE_SUMMARY_DF_REQUIRED_COLUMNS = {
        "issue_type": object,
        "score": (float, np.floating),
        "num_issues": (int, np.integer),
    }

    INFO_DICT_REQUIRED_KEYS_PER_ISSUE: Dict[str, Set[str]] = {
        "label": {
            "num_label_issues",
            "average_label_quality",
            "given_label",
            "predicted_label",
            "confident_joint",
            "classes_by_label_quality",
            "overlapping_classes",
            "confident_thresholds",
            "find_issues_inputs",
        },
        "outlier": {
            "average_ood_score",
            "threshold",
            "issue_threshold",
            "find_issues_inputs",
        },
        "near_duplicate": {
            "average_near_duplicate_score",
            "near_duplicate_sets",
            "metric",
            "k",
            "threshold",
            "nearest_neighbor",
            "distance_to_nearest_neighbor",
            "median_distance_to_nearest_neighbor",
        },
        "data_valuation": {
            "num_low_valuation_issues",
            "average_data_valuation",
            "metric",
            "k",
            "threshold",
        },
    }

    GET_ISSUES_EXTRA_COLUMNS: Dict[str, Set[str]] = {
        "label": {"given_label", "predicted_label"},
        "near_duplicate": {"near_duplicate_sets", "distance_to_nearest_neighbor"},
    }

    @classmethod
    def get_expected_issues_columns(cls, issue_name: str) -> List[str]:
        """Returns the expected column names for a given issue type in the issues DataFrame."""
        return [
            col.format(issue_name=issue_name)
            for col in cls.ISSUES_DF_REQUIRED_COLUMNS_PER_ISSUE.keys()
        ]

    @classmethod
    def validate_issues_dataframe(
        cls,
        df: pd.DataFrame,
        issue_name: str,
        num_examples: int,
    ) -> Dict[str, Any]:
        """
        Validates that an issues DataFrame conforms to the contract.

        Parameters
        ----------
        df : pd.DataFrame
            The issues DataFrame to validate (can be subset for a specific issue).
        issue_name : str
            The issue type name (e.g., "label", "outlier").
        num_examples : int
            Expected number of rows (examples) in the DataFrame.

        Returns
        -------
        validation_report : Dict[str, Any]
            A report containing validation results and any errors.
        """
        errors: List[str] = []
        warnings: List[str] = []

        expected_columns = cls.get_expected_issues_columns(issue_name)

        if len(df) != num_examples:
            errors.append(
                f"Expected {num_examples} rows, but got {len(df)}"
            )

        for col in expected_columns:
            if col not in df.columns:
                errors.append(f"Missing required column: '{col}'")
            else:
                col_template = col.replace(issue_name, "{issue_name}")
                expected_dtypes = cls.ISSUES_DF_REQUIRED_COLUMNS_PER_ISSUE[col_template]
                actual_dtype = df[col].dtype

                if "is_" in col:
                    if actual_dtype.kind != "b":
                        errors.append(
                            f"Column '{col}' should be boolean, but got dtype: {actual_dtype}"
                        )
                else:
                    if actual_dtype.kind not in {"i", "f"}:
                        errors.append(
                            f"Column '{col}' should be numeric, but got dtype: {actual_dtype}"
                        )

        score_col = f"{issue_name}_score"
        if score_col in df.columns:
            scores = df[score_col].values
            if not (np.all(scores >= 0) and np.all(scores <= 1)):
                warnings.append(
                    f"Column '{score_col}' contains values outside [0, 1] range. "
                    f"Min: {scores.min()}, Max: {scores.max()}"
                )

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "issue_name": issue_name,
            "num_examples": num_examples,
        }

    @classmethod
    def validate_issue_summary_dataframe(
        cls,
        df: pd.DataFrame,
        expected_issue_types: List[str],
    ) -> Dict[str, Any]:
        """
        Validates that an issue_summary DataFrame conforms to the contract.

        Parameters
        ----------
        df : pd.DataFrame
            The issue_summary DataFrame to validate.
        expected_issue_types : List[str]
            List of issue types expected to be present.

        Returns
        -------
        validation_report : Dict[str, Any]
            A report containing validation results and any errors.
        """
        errors: List[str] = []
        warnings: List[str] = []

        for col, expected_dtypes in cls.ISSUE_SUMMARY_DF_REQUIRED_COLUMNS.items():
            if col not in df.columns:
                errors.append(f"Missing required column in issue_summary: '{col}'")
            else:
                actual_dtype = df[col].dtype
                if col == "issue_type":
                    if actual_dtype.kind not in {"O", "U", "S"}:
                        errors.append(
                            f"Column '{col}' should be string/object, but got dtype: {actual_dtype}"
                        )
                elif col == "score":
                    if actual_dtype.kind != "f":
                        warnings.append(
                            f"Column '{col}' is typically float, but got dtype: {actual_dtype}"
                        )
                    if not (df[col].between(0, 1).all()):
                        warnings.append(
                            f"Column '{col}' contains values outside [0, 1] range"
                        )
                elif col == "num_issues":
                    if actual_dtype.kind not in {"i", "u"}:
                        warnings.append(
                            f"Column '{col}' is typically integer, but got dtype: {actual_dtype}"
                        )
                    if (df[col] < 0).any():
                        errors.append(f"Column '{col}' contains negative values")

        actual_issue_types = set(df["issue_type"].tolist()) if "issue_type" in df.columns else set()
        expected_set = set(expected_issue_types)

        if not expected_set.issubset(actual_issue_types):
            missing = expected_set - actual_issue_types
            errors.append(
                f"Missing expected issue types in issue_summary: {missing}. "
                f"Actual: {actual_issue_types}"
            )

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "expected_issue_types": expected_issue_types,
            "actual_issue_types": list(actual_issue_types),
        }

    @classmethod
    def validate_info_dict(
        cls,
        info: Dict[str, Any],
        issue_name: str,
    ) -> Dict[str, Any]:
        """
        Validates that the info dict for an issue type conforms to the contract.

        Parameters
        ----------
        info : Dict[str, Any]
            The info dict for a specific issue type (from get_info(issue_name)).
        issue_name : str
            The issue type name.

        Returns
        -------
        validation_report : Dict[str, Any]
            A report containing validation results and any errors/warnings.
        """
        errors: List[str] = []
        warnings: List[str] = []

        expected_keys = cls.INFO_DICT_REQUIRED_KEYS_PER_ISSUE.get(issue_name, set())

        if expected_keys:
            present_keys = set(info.keys())
            missing_keys = expected_keys - present_keys

            if missing_keys:
                if issue_name in ["outlier", "data_valuation"]:
                    warnings.append(
                        f"Some expected keys missing from {issue_name} info: {missing_keys}. "
                        f"This may be OK depending on detection method used."
                    )
                else:
                    errors.append(
                        f"Missing expected keys from {issue_name} info: {missing_keys}"
                    )

        if issue_name == "label":
            if "given_label" in info and "predicted_label" in info:
                given = info["given_label"]
                predicted = info["predicted_label"]
                if len(given) != len(predicted):
                    errors.append(
                        f"given_label length ({len(given)}) != predicted_label length ({len(predicted)})"
                    )

        if issue_name == "near_duplicate":
            if "near_duplicate_sets" in info:
                nd_sets = info["near_duplicate_sets"]
                if not isinstance(nd_sets, (list, np.ndarray)):
                    errors.append("near_duplicate_sets should be a list or array")

            if "nearest_neighbor" in info:
                nn = info["nearest_neighbor"]
                if not isinstance(nn, (list, np.ndarray)):
                    warnings.append("nearest_neighbor is not a list/array")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "issue_name": issue_name,
            "info_keys": list(info.keys()),
        }

    @classmethod
    def validate_health_score(
        cls,
        health_score: float,
        issue_summary: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Validates that health_score is computed correctly.

        The health_score should be the mean of issue_summary['score'].

        Parameters
        ----------
        health_score : float
            The computed health score.
        issue_summary : pd.DataFrame
            The issue_summary DataFrame.

        Returns
        -------
        validation_report : Dict[str, Any]
            A report containing validation results.
        """
        errors: List[str] = []
        warnings: List[str] = []

        if health_score is None:
            return {
                "valid": False,
                "errors": ["health_score is None"],
                "warnings": [],
                "health_score": None,
                "expected_score": None,
            }

        expected_score = issue_summary["score"].mean()

        if not np.isclose(health_score, expected_score, rtol=1e-9):
            errors.append(
                f"health_score ({health_score}) does not match expected value ({expected_score}). "
                f"It should be the mean of issue_summary['score']."
            )

        if not (0 <= health_score <= 1):
            warnings.append(
                f"health_score ({health_score}) is outside the expected [0, 1] range"
            )

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "health_score": health_score,
            "expected_score": expected_score,
        }


class TestOutputContracts:
    """Tests for the OutputContracts validation logic itself."""

    @pytest.fixture
    def contracts(self):
        return OutputContracts()

    def test_get_expected_issues_columns(self, contracts):
        """Test that expected columns are generated correctly."""
        for issue_name in ["label", "outlier", "near_duplicate", "data_valuation"]:
            cols = contracts.get_expected_issues_columns(issue_name)
            assert f"is_{issue_name}_issue" in cols
            assert f"{issue_name}_score" in cols
            assert len(cols) == 2

    def test_validate_issues_dataframe_valid(self, contracts):
        """Test validation of a valid issues DataFrame."""
        df = pd.DataFrame({
            "is_label_issue": [True, False, True],
            "label_score": [0.1, 0.9, 0.5],
        })

        result = contracts.validate_issues_dataframe(df, "label", num_examples=3)
        assert result["valid"] is True
        assert len(result["errors"]) == 0

    def test_validate_issues_dataframe_invalid_dtype(self, contracts):
        """Test validation catches invalid dtypes."""
        df = pd.DataFrame({
            "is_label_issue": ["yes", "no", "maybe"],
            "label_score": [0.1, 0.9, 0.5],
        })

        result = contracts.validate_issues_dataframe(df, "label", num_examples=3)
        assert result["valid"] is False
        assert any("boolean" in e for e in result["errors"])

    def test_validate_issue_summary_dataframe_valid(self, contracts):
        """Test validation of a valid issue_summary DataFrame."""
        df = pd.DataFrame({
            "issue_type": ["label", "outlier"],
            "score": [0.8, 0.9],
            "num_issues": [5, 10],
        })

        result = contracts.validate_issue_summary_dataframe(df, ["label", "outlier"])
        assert result["valid"] is True
        assert len(result["errors"]) == 0

    def test_validate_health_score_correct(self, contracts):
        """Test health_score validation when computed correctly."""
        issue_summary = pd.DataFrame({
            "issue_type": ["label", "outlier"],
            "score": [0.8, 0.9],
            "num_issues": [5, 10],
        })

        health_score = issue_summary["score"].mean()
        result = contracts.validate_health_score(health_score, issue_summary)
        assert result["valid"] is True

    def test_validate_health_score_incorrect(self, contracts):
        """Test health_score validation catches incorrect values."""
        issue_summary = pd.DataFrame({
            "issue_type": ["label", "outlier"],
            "score": [0.8, 0.9],
            "num_issues": [5, 10],
        })

        result = contracts.validate_health_score(0.5, issue_summary)
        assert result["valid"] is False
        assert any("does not match" in e for e in result["errors"])
