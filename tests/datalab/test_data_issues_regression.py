import warnings
import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock

from cleanlab.datalab.datalab import Datalab
from cleanlab.datalab.internal.data import Data
from cleanlab.datalab.internal.data_issues import DataIssues, _ClassificationInfoStrategy
from cleanlab.datalab.internal.issue_manager import IssueManager
from cleanlab.datalab.internal.issue_manager_factory import REGISTRY, register
from cleanlab.datalab.internal.task import Task


SEED = 42


@pytest.fixture
def test_features():
    np.random.seed(SEED)
    N = 10
    return np.random.rand(N, 5)


@pytest.fixture
def test_labels():
    np.random.seed(SEED)
    N = 10
    return np.random.randint(0, 3, size=N)


@pytest.fixture
def small_lab(test_features, test_labels):
    return Datalab(
        data={"features": test_features, "label": test_labels}, 
        label_name="label"
    )


@pytest.fixture
def pred_probs_small(test_labels):
    np.random.seed(SEED)
    N = len(test_labels)
    K = len(np.unique(test_labels))
    pred_probs = np.random.rand(N, K)
    pred_probs = pred_probs / pred_probs.sum(axis=1, keepdims=True)
    return pred_probs


class TestRepeatFindIssuesCoverage:
    """Tests for same issue_type repeated find_issues coverage behavior."""

    def test_repeat_find_issues_overwrites_issues_columns(self, small_lab, pred_probs_small):
        """Test that repeated find_issues for the same issue_type overwrites issues columns.
        
        This is critical regression test to ensure:
        1. Columns in issues DataFrame are overwritten, not duplicated
        2. Warning is issued when overwriting occurs
        """
        small_lab.find_issues(pred_probs=pred_probs_small, issue_types={"label": {}})
        
        first_issues = small_lab.issues.copy()
        first_summary = small_lab.issue_summary.copy()
        
        assert "is_label_issue" in first_issues.columns
        assert "label_score" in first_issues.columns
        assert "label" in first_summary["issue_type"].values
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            small_lab.find_issues(pred_probs=pred_probs_small, issue_types={"label": {}})
            
            overwrite_warnings = [
                warning for warning in w 
                if any(text in str(warning.message) for text in ["Overwriting", "overwriting"])
            ]
            assert len(overwrite_warnings) > 0, "Should warn when overwriting existing issues"
        
        second_issues = small_lab.issues
        second_summary = small_lab.issue_summary
        
        label_columns_1 = [c for c in first_issues.columns if "label" in c]
        label_columns_2 = [c for c in second_issues.columns if "label" in c]
        assert len(label_columns_1) == len(label_columns_2), "Should not duplicate columns"
        
        label_rows_1 = first_summary[first_summary["issue_type"] == "label"]
        label_rows_2 = second_summary[second_summary["issue_type"] == "label"]
        assert len(label_rows_1) == 1
        assert len(label_rows_2) == 1, "Should have exactly one row per issue_type in summary"

    def test_incremental_different_issue_types_preserves_columns(self, small_lab, pred_probs_small, test_features):
        """Test that finding different issue types incrementally preserves all columns."""
        small_lab.find_issues(pred_probs=pred_probs_small, issue_types={"label": {}})
        first_issues = small_lab.issues.copy()
        first_summary = small_lab.issue_summary.copy()
        
        assert "is_label_issue" in first_issues.columns
        assert "label_score" in first_issues.columns
        assert len(first_summary) == 1
        
        small_lab.find_issues(features=test_features, issue_types={"outlier": {"k": 3}})
        second_issues = small_lab.issues
        second_summary = small_lab.issue_summary
        
        assert "is_label_issue" in second_issues.columns
        assert "label_score" in second_issues.columns
        assert "is_outlier_issue" in second_issues.columns
        assert "outlier_score" in second_issues.columns
        assert len(second_summary) == 2


class TestMissingIssueTypeErrorMessages:
    """Tests for stable error messages when accessing missing issue types."""

    def test_get_issues_for_missing_issue_type_after_partial_run(self, small_lab, pred_probs_small):
        """Test that get_issues raises stable error for issue types not yet checked.
        
        This tests the scenario where some issue types were checked but others weren't.
        """
        small_lab.find_issues(pred_probs=pred_probs_small, issue_types={"label": {}})
        
        assert "is_label_issue" in small_lab.issues.columns
        
        with pytest.raises(ValueError) as exc_info:
            small_lab.get_issues("outlier")
        
        error_msg = str(exc_info.value)
        assert "outlier" in error_msg
        assert "No columns found" in error_msg or "find_issues" in error_msg

    def test_get_info_for_missing_issue_type(self, small_lab):
        """Test that get_info raises stable error for missing issue types."""
        with pytest.raises(ValueError) as exc_info:
            small_lab.get_info("label")
        
        error_msg = str(exc_info.value)
        assert "label" in error_msg
        assert "not found" in error_msg or "not computed" in error_msg

    def test_get_issue_summary_for_missing_issue_type(self, small_lab, pred_probs_small):
        """Test that get_issue_summary raises stable error for missing issue types."""
        small_lab.find_issues(pred_probs=pred_probs_small, issue_types={"label": {}})
        
        with pytest.raises(ValueError) as exc_info:
            small_lab.get_issue_summary("outlier")
        
        error_msg = str(exc_info.value)
        assert "outlier" in error_msg
        assert "not found" in error_msg

    def test_get_issues_before_any_find_issues(self, small_lab):
        """Test that get_issues raises appropriate error before any find_issues call."""
        with pytest.raises(ValueError) as exc_info:
            small_lab.get_issues()
        
        error_msg = str(exc_info.value)
        assert "No issues available" in error_msg or "find_issues" in error_msg

    def test_get_issue_summary_before_any_find_issues(self, small_lab):
        """Test that get_issue_summary raises appropriate error before any find_issues call."""
        with pytest.raises(ValueError) as exc_info:
            small_lab.get_issue_summary()
        
        error_msg = str(exc_info.value)
        assert "No issues found" in error_msg or "find_issues" in error_msg

    def test_get_specific_issue_before_any_find_issues(self, small_lab):
        """Test that get_issues("label") raises appropriate error when no issues exist at all."""
        with pytest.raises(ValueError) as exc_info:
            small_lab.get_issues("label")
        
        error_msg = str(exc_info.value)
        assert "No issues available" in error_msg or "find_issues" in error_msg


class TestIssueTypeSpecificColumnsAndScores:
    """Tests for issue-type specific columns and score ranges."""

    def test_label_issues_class_name_conversion(self, small_lab, pred_probs_small):
        """Test that given_label and predicted_label are converted to class names."""
        original_labels = small_lab.class_names
        small_lab.find_issues(pred_probs=pred_probs_small, issue_types={"label": {}})
        
        label_info = small_lab.get_info("label")
        assert "given_label" in label_info
        assert "predicted_label" in label_info
        assert "class_names" in label_info
        assert label_info["class_names"] == original_labels
        
        given_labels = label_info["given_label"]
        for label in given_labels:
            assert label in original_labels, f"Given label {label} should be in class_names {original_labels}"
        
        predicted_labels = label_info["predicted_label"]
        for label in predicted_labels:
            assert label in original_labels, f"Predicted label {label} should be in class_names {original_labels}"

    def test_label_get_issues_includes_extra_columns(self, small_lab, pred_probs_small):
        """Test that get_issues("label") includes given_label and predicted_label columns."""
        small_lab.find_issues(pred_probs=pred_probs_small, issue_types={"label": {}})
        
        label_issues = small_lab.get_issues("label")
        
        assert "is_label_issue" in label_issues.columns
        assert "label_score" in label_issues.columns
        assert "given_label" in label_issues.columns
        assert "predicted_label" in label_issues.columns
        
        original_labels = small_lab.class_names
        for label in label_issues["given_label"]:
            assert label in original_labels
        
        for label in label_issues["predicted_label"]:
            assert label in original_labels

    def test_near_duplicate_extra_columns(self, small_lab, test_features):
        """Test that near_duplicate issues include near_duplicate_sets and distance_to_nearest_neighbor."""
        small_lab.find_issues(features=test_features, issue_types={"near_duplicate": {"k": 3}})
        
        near_dup_info = small_lab.get_info("near_duplicate")
        assert "near_duplicate_sets" in near_dup_info
        assert "distance_to_nearest_neighbor" in near_dup_info
        
        near_dup_issues = small_lab.get_issues("near_duplicate")
        assert "is_near_duplicate_issue" in near_dup_issues.columns
        assert "near_duplicate_score" in near_dup_issues.columns
        assert "near_duplicate_sets" in near_dup_issues.columns
        assert "distance_to_nearest_neighbor" in near_dup_issues.columns

    def test_data_valuation_score_range(self, small_lab, test_features):
        """Test that data_valuation scores are in [0, 1] range."""
        small_lab.find_issues(features=test_features, issue_types={"outlier": {"k": 3}})
        small_lab.find_issues(issue_types={"data_valuation": {"k": 3}})
        
        data_val_issues = small_lab.get_issues("data_valuation")
        scores = data_val_issues["data_valuation_score"].values
        
        assert all(0 <= score <= 1 for score in scores), "All data_valuation scores should be in [0, 1]"
        
        summary = small_lab.get_issue_summary("data_valuation")
        summary_score = summary["score"].values[0]
        assert 0 <= summary_score <= 1, "Summary score should be in [0, 1]"

    def test_health_score_calculation(self, small_lab, pred_probs_small, test_features):
        """Test that health_score is correctly calculated as mean of issue_summary scores."""
        small_lab.find_issues(pred_probs=pred_probs_small, issue_types={"label": {}})
        small_lab.find_issues(features=test_features, issue_types={"outlier": {"k": 3}})
        
        health_score = small_lab.get_info("statistics")["health_score"]
        expected_health_score = small_lab.issue_summary["score"].mean()
        
        assert health_score == expected_health_score, "Health score should be mean of issue_summary scores"
        assert 0 <= health_score <= 1, "Health score should be in [0, 1]"


class TestCustomIssueManagerScenarios:
    """Tests for custom IssueManager scenarios: minimal implementation, duplicate registration, save/load."""

    def test_minimal_issue_manager_implementation(self, small_lab):
        """Test that a minimal IssueManager implementation works correctly."""
        class MinimalIssueManager(IssueManager):
            issue_name = "minimal_test"
            
            def find_issues(self, **kwargs) -> None:
                N = len(self.datalab.data)
                scores = np.linspace(0, 1, N)
                self.issues = pd.DataFrame({
                    f"is_{self.issue_name}_issue": scores < 0.3,
                    self.issue_score_key: scores,
                })
                self.summary = self.make_summary(score=scores.mean())
        
        register(MinimalIssueManager)
        
        small_lab.find_issues(issue_types={"minimal_test": {}})
        
        issues = small_lab.get_issues("minimal_test")
        assert "is_minimal_test_issue" in issues.columns
        assert "minimal_test_score" in issues.columns
        
        summary = small_lab.get_issue_summary("minimal_test")
        assert summary["issue_type"].values[0] == "minimal_test"
        
        if Task.CLASSIFICATION in REGISTRY and "minimal_test" in REGISTRY[Task.CLASSIFICATION]:
            del REGISTRY[Task.CLASSIFICATION]["minimal_test"]

    def test_duplicate_registration_warning(self, small_lab, monkeypatch):
        """Test that duplicate registration prints warning message."""
        import io
        import sys
        
        class OriginalIssueManager(IssueManager):
            issue_name = "dup_test"
            def find_issues(self, **kwargs):
                pass
        
        class NewIssueManager(IssueManager):
            issue_name = "dup_test"
            def find_issues(self, **kwargs):
                pass
        
        captured_output = io.StringIO()
        monkeypatch.setattr(sys, "stdout", captured_output)
        
        register(OriginalIssueManager)
        register(NewIssueManager)
        
        output = captured_output.getvalue()
        assert "Warning" in output
        assert "Overwriting" in output
        assert "dup_test" in output
        
        assert REGISTRY[Task.CLASSIFICATION].get("dup_test") == NewIssueManager
        
        if Task.CLASSIFICATION in REGISTRY and "dup_test" in REGISTRY[Task.CLASSIFICATION]:
            del REGISTRY[Task.CLASSIFICATION]["dup_test"]

    def test_save_load_issues_consistency(self, small_lab, pred_probs_small, test_features, tmp_path):
        """Test that save/load preserves issues, info, and summary consistency."""
        small_lab.find_issues(pred_probs=pred_probs_small, issue_types={"label": {}})
        small_lab.find_issues(features=test_features, issue_types={"outlier": {"k": 3}})
        
        original_issues = small_lab.issues.copy()
        original_summary = small_lab.issue_summary.copy()
        original_info = {k: v for k, v in small_lab.info.items() if k != "statistics"}
        
        save_path = tmp_path / "saved_datalab"
        small_lab.save(str(save_path), force=True)
        
        loaded_lab = Datalab.load(str(save_path))
        
        pd.testing.assert_frame_equal(
            loaded_lab.issues, 
            original_issues,
            check_dtype=False,
            check_names=True,
        )
        
        pd.testing.assert_frame_equal(
            loaded_lab.issue_summary,
            original_summary,
            check_dtype=False,
            check_names=True,
        )
        
        for key in original_info:
            assert key in loaded_lab.info, f"Key {key} missing from loaded info"

    def test_save_load_with_custom_issue_manager(self, small_lab, tmp_path):
        """Test that save/load works with custom IssueManager results."""
        class SavableTestManager(IssueManager):
            issue_name = "savable_test"
            
            def find_issues(self, **kwargs) -> None:
                N = len(self.datalab.data)
                scores = np.ones(N) * 0.5
                self.issues = pd.DataFrame({
                    f"is_{self.issue_name}_issue": [False] * N,
                    self.issue_score_key: scores,
                })
                self.summary = self.make_summary(score=0.5)
                self.info = {"custom_key": "custom_value", "numeric": [1, 2, 3]}
        
        register(SavableTestManager)
        small_lab.find_issues(issue_types={"savable_test": {}})
        
        original_issues = small_lab.get_issues("savable_test")
        original_summary = small_lab.get_issue_summary("savable_test")
        original_info = small_lab.get_info("savable_test")
        
        save_path = tmp_path / "saved_custom"
        small_lab.save(str(save_path), force=True)
        
        loaded_lab = Datalab.load(str(save_path))
        
        loaded_issues = loaded_lab.get_issues("savable_test")
        loaded_summary = loaded_lab.get_issue_summary("savable_test")
        loaded_info = loaded_lab.get_info("savable_test")
        
        pd.testing.assert_frame_equal(loaded_issues, original_issues, check_dtype=False)
        pd.testing.assert_frame_equal(loaded_summary, original_summary, check_dtype=False)
        assert loaded_info == original_info
        
        if Task.CLASSIFICATION in REGISTRY and "savable_test" in REGISTRY[Task.CLASSIFICATION]:
            del REGISTRY[Task.CLASSIFICATION]["savable_test"]


class TestDataIssuesDirectRegression:
    """Direct tests for DataIssues class regression scenarios."""

    def test_collect_issues_from_issue_manager_overwrites(self):
        """Test that DataIssues.collect_issues_from_issue_manager correctly handles duplicates."""
        data = Data(
            data={"label": [0, 1, 0, 1]},
            task=Task.CLASSIFICATION,
            label_name="label",
        )
        data_issues = DataIssues(data=data, strategy=_ClassificationInfoStrategy)
        
        mock_manager_1 = MagicMock()
        mock_manager_1.issue_name = "test_issue"
        mock_manager_1.issues = pd.DataFrame({
            "is_test_issue_issue": [True, False, True, False],
            "test_issue_score": [0.1, 0.9, 0.2, 0.8],
        })
        mock_manager_1.summary = pd.DataFrame({
            "issue_type": ["test_issue"],
            "score": [0.5],
        })
        mock_manager_1.info = {"info_key": "first_value"}
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            data_issues.collect_issues_from_issue_manager(mock_manager_1)
            
            assert len(w) == 0, "No warnings on first collect"
        
        assert len(data_issues.issues.columns) == 2
        assert len(data_issues.issue_summary) == 1
        assert "test_issue" in data_issues.info
        
        mock_manager_2 = MagicMock()
        mock_manager_2.issue_name = "test_issue"
        mock_manager_2.issues = pd.DataFrame({
            "is_test_issue_issue": [False, False, False, False],
            "test_issue_score": [1.0, 1.0, 1.0, 1.0],
        })
        mock_manager_2.summary = pd.DataFrame({
            "issue_type": ["test_issue"],
            "score": [1.0],
        })
        mock_manager_2.info = {"info_key": "second_value"}
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            data_issues.collect_issues_from_issue_manager(mock_manager_2)
            
            overwrite_warnings = [
                warning for warning in w 
                if any(text in str(warning.message).lower() for text in ["overwriting", "overwriting"])
            ]
            assert len(overwrite_warnings) > 0, "Should warn when overwriting"
        
        assert len(data_issues.issues.columns) == 2, "Should not duplicate columns"
        assert len(data_issues.issue_summary) == 1, "Should not duplicate rows in summary"
        
        final_scores = data_issues.issues["test_issue_score"].values
        np.testing.assert_array_equal(final_scores, [1.0, 1.0, 1.0, 1.0])
        
        final_summary_score = data_issues.issue_summary["score"].values[0]
        assert final_summary_score == 1.0
        
        assert data_issues.info["test_issue"]["info_key"] == "second_value"
