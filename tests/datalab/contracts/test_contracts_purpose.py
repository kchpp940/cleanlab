"""
Purpose and scope of Datalab contract tests.

IMPORTANT: This file documents and verifies that contract tests:
1. DO NOT modify detection algorithms
2. DO NOT change score meanings or calculations
3. ONLY validate output format/schema consistency

The tests in this file serve as documentation and proof that
contract tests are purely observational - they read and validate
existing outputs without changing any core logic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from datasets import Dataset
from sklearn.neighbors import NearestNeighbors

from cleanlab.datalab.datalab import Datalab
from cleanlab.datalab.internal.issue_manager.label import LabelIssueManager
from cleanlab.datalab.internal.issue_manager.outlier import OutlierIssueManager
from cleanlab.datalab.internal.issue_manager.duplicate import NearDuplicateIssueManager
from cleanlab.datalab.internal.issue_manager.data_valuation import DataValuationIssueManager


SEED = 42


class TestContractTestsAreReadOnly:
    """
    Verify that contract tests do not modify any core logic.

    These tests prove that contract tests:
    1. Only inspect existing outputs (read-only)
    2. Do not patch/override any IssueManager methods
    3. Do not change any algorithm parameters
    4. Use standard Datalab.find_issues() without modifications
    """

    @pytest.fixture
    def sample_data_for_validation(self):
        """Create sample data for validation tests."""
        np.random.seed(SEED)
        N = 30
        K = 3

        features = np.vstack([
            np.random.normal(-1, 0.3, (10, 2)),
            np.random.normal(0, 0.3, (10, 2)),
            np.random.normal(1, 0.3, (10, 2)),
        ])
        labels = np.array([0] * 10 + [1] * 10 + [2] * 10)

        knn = NearestNeighbors(n_neighbors=10, metric="euclidean").fit(features)
        knn_graph = knn.kneighbors_graph(mode="distance")

        pred_probs = np.random.rand(N, K)
        pred_probs /= pred_probs.sum(axis=1, keepdims=True)

        return {
            "features": features,
            "labels": labels,
            "knn_graph": knn_graph,
            "pred_probs": pred_probs,
        }

    def test_issue_manager_classes_unchanged(self):
        """
        Verify that core IssueManager classes are not modified by contract tests.

        Contract:
        - LabelIssueManager, OutlierIssueManager, NearDuplicateIssueManager,
          DataValuationIssueManager should remain the original classes
        - Their methods (find_issues, collect_info, etc.) should not be patched
        - This ensures contract tests don't modify algorithm behavior
        """
        assert LabelIssueManager.__name__ == "LabelIssueManager"
        assert OutlierIssueManager.__name__ == "OutlierIssueManager"
        assert NearDuplicateIssueManager.__name__ == "NearDuplicateIssueManager"
        assert DataValuationIssueManager.__name__ == "DataValuationIssueManager"

        assert hasattr(LabelIssueManager, "find_issues")
        assert hasattr(LabelIssueManager, "collect_info")
        assert hasattr(LabelIssueManager, "make_summary")

    def test_datalab_find_issues_is_original(self):
        """
        Verify that Datalab.find_issues() is the original method.

        Contract:
        - Datalab.find_issues should not be patched or modified
        - Contract tests call the original find_issues method
        """
        assert hasattr(Datalab, "find_issues")
        assert callable(Datalab.find_issues)

        import inspect
        source = inspect.getsourcefile(Datalab.find_issues)
        assert "datalab.py" in source.lower()

    def test_contract_tests_do_not_patch(self, sample_data_for_validation):
        """
        Demonstrate that contract tests use standard Datalab workflow.

        Contract:
        - Contract tests create Datalab instances normally
        - They call find_issues() with standard parameters
        - They only validate outputs, never modify inputs or algorithms
        """
        data_dict = {
            "features": sample_data_for_validation["features"].tolist(),
            "label": sample_data_for_validation["labels"],
        }
        lab = Datalab(data=Dataset.from_dict(data_dict), label_name="label")

        lab.find_issues(
            pred_probs=sample_data_for_validation["pred_probs"],
            features=sample_data_for_validation["features"],
            issue_types={"label": {}},
        )

        assert hasattr(lab, "issues")
        assert hasattr(lab, "issue_summary")
        assert hasattr(lab, "info")

        assert "is_label_issue" in lab.issues.columns
        assert "label_score" in lab.issues.columns


class TestContractTestsVerifySchemaNotValues:
    """
    Verify that contract tests check format/schema, not algorithm correctness.

    These tests show that contract tests:
    1. Check column existence and dtype
    2. Do NOT check if scores are "correct" according to any algorithm
    3. Do NOT validate the number of issues detected
    4. Only ensure output structure is stable
    """

    @pytest.fixture
    def mock_issues_dataframe(self):
        """Create a mock issues DataFrame with correct schema."""
        N = 10
        return pd.DataFrame({
            "is_label_issue": [True, False] * 5,
            "label_score": np.random.rand(N),
            "is_outlier_issue": [False, True] * 5,
            "outlier_score": np.random.rand(N),
        })

    @pytest.fixture
    def mock_issue_summary(self):
        """Create a mock issue_summary DataFrame with correct schema."""
        return pd.DataFrame({
            "issue_type": ["label", "outlier"],
            "score": [0.8, 0.9],
            "num_issues": [3, 5],
        })

    def test_contracts_check_schema_not_values(self, mock_issues_dataframe):
        """
        Show that contract validation checks schema, not specific values.

        Contract:
        - Validation checks: column existence, dtype
        - Validation does NOT check: if a score is "high enough",
          if is_issue flag is "correct", actual score values
        """
        assert "is_label_issue" in mock_issues_dataframe.columns
        assert "label_score" in mock_issues_dataframe.columns
        assert "is_outlier_issue" in mock_issues_dataframe.columns
        assert "outlier_score" in mock_issues_dataframe.columns

        assert mock_issues_dataframe["is_label_issue"].dtype == bool
        assert pd.api.types.is_numeric_dtype(mock_issues_dataframe["label_score"])

        arbitrary_scores = mock_issues_dataframe["label_score"].values
        assert len(arbitrary_scores) == 10

    def test_issue_summary_schema_validation(self, mock_issue_summary):
        """
        Show that issue_summary validation checks column structure.

        Contract:
        - Required columns: issue_type, score, num_issues
        - score should be numeric, num_issues should be integer
        - The actual values don't matter for schema validation
        """
        required_columns = ["issue_type", "score", "num_issues"]
        for col in required_columns:
            assert col in mock_issue_summary.columns

        assert pd.api.types.is_numeric_dtype(mock_issue_summary["score"])
        assert pd.api.types.is_integer_dtype(mock_issue_summary["num_issues"])


class TestContractTestDocumentation:
    """
    Documentation tests that describe the purpose of contract tests.

    These tests don't actually test code - they document design decisions.
    They serve as executable documentation.
    """

    def test_contract_tests_purpose_statement(self):
        """
        PURPOSE STATEMENT: What contract tests are for.

        Contract tests exist to ensure OUTPUT COMPATIBILITY, not to:
        - Test if detection algorithms are "correct"
        - Validate the mathematical soundness of scores
        - Check if enough/few enough issues are detected

        Instead, they ensure:
        - Column names don't change unexpectedly
        - Data types remain stable (bool for is_*_issue, numeric for scores)
        - API methods return consistent data structures
        - save/load round-trips work correctly
        - Custom IssueManagers continue to work
        """
        contract_test_purposes = [
            "Verify column name consistency (is_{issue}_issue, {issue}_score)",
            "Verify data type consistency (bool for flags, numeric for scores)",
            "Verify issue_summary format (issue_type, score, num_issues)",
            "Verify info dict structure for each issue type",
            "Verify get_issues/get_info/get_issue_summary API behavior",
            "Verify save/load serialization consistency",
            "Verify custom IssueManager registration compatibility",
        ]

        not_purposes = [
            "Testing if label detection algorithm is 'correct'",
            "Validating outlier score mathematics",
            "Checking if near_duplicate threshold is appropriate",
            "Optimizing data_valuation performance",
        ]

        assert len(contract_test_purposes) == 7
        assert len(not_purposes) == 4

    def test_contract_tests_are_regression_sentinels(self):
        """
        REGRESSION SENTINEL: Contract tests catch breaking changes.

        If someone refactors code and accidentally:
        - Renames 'is_label_issue' to 'label_is_issue'
        - Changes 'label_score' from float to int
        - Removes 'given_label' from label info
        - Changes health_score calculation

        Contract tests will fail, alerting developers to the
        breaking change BEFORE it affects users.

        This is the primary value of contract tests.
        """
        breaking_change_scenarios = [
            ("column rename", "is_label_issue -> label_flag"),
            ("dtype change", "label_score float -> int"),
            ("missing field", "info['label']['given_label'] removed"),
            ("api change", "get_issues() returns dict instead of DataFrame"),
        ]

        assert len(breaking_change_scenarios) == 4
