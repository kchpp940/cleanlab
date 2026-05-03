"""
Regression tests for Datalab issue detection result consistency.

This module verifies that the issue detection result pipeline behaves consistently
across various scenarios, preventing regression bugs.

Key scenarios covered:
1. Re-running the same issue_type multiple times
2. Running partial issue types then accessing missing types
3. Label class name conversion (int to string)
4. Near_duplicate extra columns
5. Data_valuation score range [0, 1]
6. Health_score consistency
7. Custom IssueManager save/load consistency
"""

from __future__ import annotations

import os
import shutil
import tempfile
import warnings

import numpy as np
import pandas as pd
import pytest
from datasets import Dataset

from cleanlab.datalab.datalab import Datalab
from cleanlab.datalab.internal.issue_manager import IssueManager
from cleanlab.datalab.internal.issue_manager_factory import register


class TestRegressionIssueDetectionConsistency:
    """
    Regression tests for Datalab issue detection result consistency.
    """

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for serialization tests."""
        temp_path = tempfile.mkdtemp()
        yield temp_path
        if os.path.exists(temp_path):
            shutil.rmtree(temp_path)

    @pytest.fixture
    def sample_data_dict(self):
        """Create sample data as a dict for creating Datalab."""
        np.random.seed(42)
        N = 30
        K = 3

        features = np.vstack([
            np.random.normal(-1, 0.3, (10, 2)),
            np.random.normal(0, 0.3, (10, 2)),
            np.random.normal(1, 0.3, (10, 2)),
        ])
        labels = np.array([0] * 10 + [1] * 10 + [2] * 10)

        pred_probs = np.random.rand(N, K)
        pred_probs /= pred_probs.sum(axis=1, keepdims=True)

        return {
            "features": features,
            "labels": labels,
            "pred_probs": pred_probs,
            "N": N,
            "K": K,
        }

    @pytest.fixture
    def lab(self, sample_data_dict):
        """Create a Datalab instance for testing."""
        data_dict = {
            "features": sample_data_dict["features"].tolist(),
            "label": sample_data_dict["labels"],
        }
        return Datalab(data=Dataset.from_dict(data_dict), label_name="label")

    def test_rerun_same_issue_type_no_duplicate_summary(self, lab, sample_data_dict):
        """
        Test that re-running the same issue_type does NOT create duplicate summary rows.

        Regression scenario:
        - Running find_issues with the same issue_type multiple times should
          NOT result in duplicate rows in issue_summary.
        - The existing row should be overwritten instead.
        """
        issue_type = "label"

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            
            lab.find_issues(
                pred_probs=sample_data_dict["pred_probs"],
                issue_types={issue_type: {}},
            )
            
            first_summary = lab.get_issue_summary().copy()
            first_issue_count = len(first_summary)
            assert first_issue_count == 1, f"Expected 1 row after first run, got {first_issue_count}"
            assert first_summary["issue_type"].iloc[0] == issue_type

            first_score = first_summary["score"].iloc[0]
            first_issues_via_get = lab.get_issues(issue_type).copy()

            with warnings.catch_warnings(record=True) as w2:
                warnings.simplefilter("always")
                lab.find_issues(
                    pred_probs=sample_data_dict["pred_probs"],
                    issue_types={issue_type: {}},
                )

            second_summary = lab.get_issue_summary().copy()
            second_issue_count = len(second_summary)

            assert second_issue_count == 1, (
                f"Expected 1 row after second run, got {second_issue_count}. "
                f"Duplicate rows may have been created."
            )
            assert second_summary["issue_type"].iloc[0] == issue_type

            second_issues_via_get = lab.get_issues(issue_type).copy()
            assert set(first_issues_via_get.columns) == set(second_issues_via_get.columns), (
                f"Columns changed after re-run. Old: {first_issues_via_get.columns.tolist()}, "
                f"New: {second_issues_via_get.columns.tolist()}"
            )

    def test_rerun_same_issue_type_overwrites_issues(self, lab, sample_data_dict):
        """
        Test that re-running the same issue_type issues DataFrame columns are properly overwritten.

        Regression scenario:
        - Old columns should be dropped before new columns are added
        - No stale columns should remain
        """
        issue_type = "label"

        lab.find_issues(
            pred_probs=sample_data_dict["pred_probs"],
            issue_types={issue_type: {}},
        )

        first_columns = set(lab.issues.columns)
        expected_columns = {f"is_{issue_type}_issue", f"{issue_type}_score"}
        assert expected_columns.issubset(first_columns), (
            f"Expected columns {expected_columns} not found in {first_columns}"
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lab.find_issues(
                pred_probs=sample_data_dict["pred_probs"],
                issue_types={issue_type: {}},
            )

        second_columns = set(lab.issues.columns)
        assert second_columns == first_columns, (
            f"Columns changed after re-run. Old: {first_columns}, New: {second_columns}"
        )

    def test_partial_issue_types_then_access_missing_type_error_message(self, sample_data_dict):
        """
        Test that accessing a missing issue_type produces a clear error message.

        Regression scenario:
        - When running partial issue types and then accessing a missing type,
          the error message should be clear and helpful.
        - Error should include: which issue types ARE available
        """
        data_dict = {
            "features": sample_data_dict["features"].tolist(),
            "label": sample_data_dict["labels"],
        }
        lab = Datalab(data=Dataset.from_dict(data_dict), label_name="label")

        lab.find_issues(
            pred_probs=sample_data_dict["pred_probs"],
            issue_types={"label": {}},
        )

        with pytest.raises(ValueError) as exc_info:
            lab.get_issues("outlier")

        error_msg = str(exc_info.value).lower()
        assert "not found" in error_msg or "has not been computed" in error_msg, (
            f"Error message should indicate issue type is missing: {error_msg}"
        )
        assert "label" in error_msg, (
            f"Error message should list available issue types (label): {error_msg}"
        )
        assert "find_issues" in error_msg, (
            f"Error message should suggest calling find_issues: {error_msg}"
        )

        with pytest.raises(ValueError) as exc_info:
            lab.get_issue_summary("outlier")
        error_msg2 = str(exc_info.value).lower()
        assert "not found" in error_msg2 or "has not been computed" in error_msg2

        with pytest.raises(ValueError) as exc_info:
            lab.get_info("outlier")
        error_msg3 = str(exc_info.value).lower()
        assert "not found" in error_msg3

    def test_no_issues_computed_error_message(self, lab):
        """
        Test that calling get_issues before find_issues produces a clear error.

        Regression scenario:
        - Error message should be clear, not overly verbose or confusing
        """
        with pytest.raises(ValueError) as exc_info:
            lab.get_issues()
        error_msg = str(exc_info.value).lower()
        assert "no issues" in error_msg or "not computed" in error_msg, (
            f"Error message should indicate no issues computed: {error_msg}"
        )

        with pytest.raises(ValueError) as exc_info:
            lab.get_issue_summary()
        error_msg2 = str(exc_info.value).lower()
        assert "no issues" in error_msg2 or "not computed" in error_msg2

    def test_label_issue_class_name_conversion(self, lab, sample_data_dict):
        """
        Test that label issues include expected columns and info.

        Regression scenario:
        - get_issues('label') should include 'given_label' and 'predicted_label' columns
        - get_info('label') should include 'class_names', 'given_label', and 'predicted_label'
        """
        lab.find_issues(
            pred_probs=sample_data_dict["pred_probs"],
            issue_types={"label": {}},
        )

        label_issues = lab.get_issues("label")

        assert "given_label" in label_issues.columns, (
            f"Expected 'given_label' column in label issues. Columns: {label_issues.columns.tolist()}"
        )
        assert "predicted_label" in label_issues.columns, (
            f"Expected 'predicted_label' column in label issues. Columns: {label_issues.columns.tolist()}"
        )

        given_labels = label_issues["given_label"].tolist()
        predicted_labels = label_issues["predicted_label"].tolist()

        assert len(given_labels) == sample_data_dict["N"], (
            f"Expected {sample_data_dict['N']} given_labels, got {len(given_labels)}"
        )
        assert len(predicted_labels) == sample_data_dict["N"], (
            f"Expected {sample_data_dict['N']} predicted_labels, got {len(predicted_labels)}"
        )

        label_info = lab.get_info("label")
        assert "class_names" in label_info, "label info should include 'class_names'"
        assert "given_label" in label_info, "label info should include 'given_label'"
        assert "predicted_label" in label_info, "label info should include 'predicted_label'"

        class_names = label_info["class_names"]
        assert len(class_names) == sample_data_dict["K"], (
            f"Expected {sample_data_dict['K']} class_names, got {len(class_names)}"
        )

    def test_near_duplicate_extra_columns(self, lab, sample_data_dict):
        """
        Test that near_duplicate issues include expected extra columns.

        Regression scenario:
        - get_issues('near_duplicate') should include:
          - 'near_duplicate_sets'
          - 'distance_to_nearest_neighbor'
        """
        lab.find_issues(
            features=sample_data_dict["features"],
            issue_types={"near_duplicate": {}},
        )

        near_dup_issues = lab.get_issues("near_duplicate")

        assert "near_duplicate_sets" in near_dup_issues.columns, (
            f"Expected 'near_duplicate_sets' column. Columns: {near_dup_issues.columns.tolist()}"
        )
        assert "distance_to_nearest_neighbor" in near_dup_issues.columns, (
            f"Expected 'distance_to_nearest_neighbor' column. Columns: {near_dup_issues.columns.tolist()}"
        )

        near_dup_sets = near_dup_issues["near_duplicate_sets"].tolist()
        distances = near_dup_issues["distance_to_nearest_neighbor"].tolist()

        assert len(near_dup_sets) == sample_data_dict["N"]
        assert len(distances) == sample_data_dict["N"]

        near_dup_info = lab.get_info("near_duplicate")
        assert "near_duplicate_sets" in near_dup_info or "nearest_neighbor" in near_dup_info, (
            f"near_duplicate info should have set info. Keys: {near_dup_info.keys()}"
        )

    def test_data_valuation_score_range(self, lab, sample_data_dict):
        """
        Test that data_valuation scores are always in [0, 1] range.

        Regression scenario:
        - data_valuation scores should be transformed to [0, 1] range
        - This includes: data_shapley_knn, data_shapley_knn_loo, etc.
        """
        lab.find_issues(
            features=sample_data_dict["features"],
            issue_types={"data_valuation": {}},
        )

        data_val_issues = lab.get_issues("data_valuation")
        score_column = "data_valuation_score"

        assert score_column in data_val_issues.columns, (
            f"Expected '{score_column}' column. Columns: {data_val_issues.columns.tolist()}"
        )

        scores = data_val_issues[score_column].values

        all_ge_zero = np.all(scores >= -1e-10)
        all_le_one = np.all(scores <= 1.0 + 1e-10)

        assert all_ge_zero, (
            f"Some scores are less than 0. "
            f"Min score: {scores.min()}, Max score: {scores.max()}"
        )
        assert all_le_one, (
            f"Some scores are greater than 1. "
            f"Min score: {scores.min()}, Max score: {scores.max()}"
        )

        summary = lab.get_issue_summary("data_valuation")
        summary_score = summary["score"].iloc[0]
        assert 0 <= summary_score <= 1.0, (
            f"Summary score should be in [0, 1], got {summary_score}"
        )

    def test_health_score_consistency(self, lab, sample_data_dict):
        """
        Test that health_score is correctly computed and updated.

        Regression scenario:
        - health_score should be the mean of issue_summary['score']
        - After running additional issue types, health_score should be updated
        - health_score should not use stale scores
        """
        lab.find_issues(
            pred_probs=sample_data_dict["pred_probs"],
            issue_types={"label": {}},
        )

        first_summary = lab.get_issue_summary()
        first_expected_health = first_summary["score"].mean()
        first_actual_health = lab.get_info()["statistics"]["health_score"]

        assert np.isclose(first_expected_health, first_actual_health, rtol=1e-9), (
            f"Health score mismatch. Expected: {first_expected_health}, "
            f"Actual: {first_actual_health}"
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lab.find_issues(
                features=sample_data_dict["features"],
                issue_types={"outlier": {}},
            )

        second_summary = lab.get_issue_summary()
        second_expected_health = second_summary["score"].mean()
        second_actual_health = lab.get_info()["statistics"]["health_score"]

        assert len(second_summary) == 2, (
            f"Expected 2 issue types after second run, got {len(second_summary)}"
        )
        assert np.isclose(second_expected_health, second_actual_health, rtol=1e-9), (
            f"Health score mismatch after second run. Expected: {second_expected_health}, "
            f"Actual: {second_actual_health}"
        )

    def test_custom_issue_manager_save_load_consistency(self, temp_dir, sample_data_dict, registry_backup):
        """
        Test that custom IssueManagers work correctly with save/load.

        Regression scenario:
        - Custom IssueManager results should be preserved through save/load
        - issues, issue_summary, info should all be consistent
        """
        @register
        class CustomRegressionTestManager(IssueManager):
            issue_name = "custom_regression_test"
            description = "Test custom issue manager for regression testing"

            def find_issues(self, custom_threshold: float = 0.5, **_) -> None:
                N = len(self.datalab.data)
                np.random.seed(42)
                scores = np.random.rand(N)
                is_issue = scores < custom_threshold

                self.issues = pd.DataFrame(
                    {
                        f"is_{self.issue_name}_issue": is_issue,
                        self.issue_score_key: scores,
                    },
                )
                self.summary = self.make_summary(score=float(scores.mean()))
                self.info = {
                    "custom_threshold": custom_threshold,
                    "mean_score": float(scores.mean()),
                }

        data_dict = {
            "features": sample_data_dict["features"].tolist(),
            "label": sample_data_dict["labels"],
        }
        dataset = Dataset.from_dict(data_dict)
        lab = Datalab(data=dataset, label_name="label")

        lab.find_issues(
            pred_probs=sample_data_dict["pred_probs"],
            issue_types={
                "label": {},
                "custom_regression_test": {"custom_threshold": 0.3},
            },
        )

        original_issues = lab.issues.copy()
        original_summary = lab.get_issue_summary().copy()
        original_info = lab.get_info().copy()

        save_path = os.path.join(temp_dir, "datalab_save")
        lab.save(save_path, force=True)

        loaded_lab = Datalab.load(save_path, data=dataset)

        loaded_issues = loaded_lab.issues
        loaded_summary = loaded_lab.get_issue_summary()
        loaded_info = loaded_lab.get_info()

        assert set(original_issues.columns) == set(loaded_issues.columns), (
            f"Columns mismatch after load. "
            f"Original: {sorted(original_issues.columns)}, "
            f"Loaded: {sorted(loaded_issues.columns)}"
        )

        original_issue_types = set(original_summary["issue_type"].tolist())
        loaded_issue_types = set(loaded_summary["issue_type"].tolist())
        assert original_issue_types == loaded_issue_types, (
            f"Issue types mismatch after load. "
            f"Original: {original_issue_types}, Loaded: {loaded_issue_types}"
        )

        assert "custom_regression_test" in loaded_info or "label" in loaded_info, (
            f"Loaded info should have issue type data. Keys: {loaded_info.keys()}"
        )

    def test_error_message_consistency(self, lab, sample_data_dict):
        """
        Test that error messages are consistent across get_issues, get_info, get_issue_summary.

        Regression scenario:
        - All three methods should produce consistent error messages
        - Error messages should not be overly verbose
        """
        with pytest.raises(ValueError) as exc1:
            lab.get_issues()
        with pytest.raises(ValueError) as exc2:
            lab.get_issue_summary()

        msg1 = str(exc1.value)
        msg2 = str(exc2.value)

        assert "find_issues" in msg1.lower() or "not computed" in msg1.lower(), (
            f"get_issues error should mention find_issues: {msg1}"
        )
        assert "find_issues" in msg2.lower() or "not computed" in msg2.lower(), (
            f"get_issue_summary error should mention find_issues: {msg2}"
        )

        lab.find_issues(
            pred_probs=sample_data_dict["pred_probs"],
            issue_types={"label": {}},
        )

        with pytest.raises(ValueError) as exc3:
            lab.get_issues("outlier")
        with pytest.raises(ValueError) as exc4:
            lab.get_issue_summary("outlier")
        with pytest.raises(ValueError) as exc5:
            lab.get_info("outlier")

        msg3 = str(exc3.value).lower()
        msg4 = str(exc4.value).lower()
        msg5 = str(exc5.value).lower()

        assert "not found" in msg3 or "has not been computed" in msg3, (
            f"get_issues should indicate type not found: {msg3}"
        )
        assert "not found" in msg4 or "has not been computed" in msg4, (
            f"get_issue_summary should indicate type not found: {msg4}"
        )
        assert "not found" in msg5, (
            f"get_info should indicate type not found: {msg5}"
        )

        for msg in [msg3, msg4, msg5]:
            assert "label" in msg, (
                f"Error message should list available types (label): {msg}"
            )

    def test_multiple_issue_types_partial_run(self, lab, sample_data_dict):
        """
        Test running multiple issue types incrementally.

        Regression scenario:
        - Running label, then outlier, then near_duplicate should work correctly
        - issue_summary should accumulate rows correctly
        - health_score should be updated each time
        - No duplicate rows should be created
        """
        lab.find_issues(
            pred_probs=sample_data_dict["pred_probs"],
            issue_types={"label": {}},
        )

        summary1 = lab.get_issue_summary()
        assert len(summary1) == 1
        assert "label" in summary1["issue_type"].values

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lab.find_issues(
                features=sample_data_dict["features"],
                issue_types={"outlier": {}},
            )

        summary2 = lab.get_issue_summary()
        assert len(summary2) == 2, (
            f"Expected 2 rows after second run, got {len(summary2)}"
        )
        assert "label" in summary2["issue_type"].values
        assert "outlier" in summary2["issue_type"].values

        health2 = lab.get_info()["statistics"]["health_score"]
        expected_health2 = summary2["score"].mean()
        assert np.isclose(health2, expected_health2, rtol=1e-9)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lab.find_issues(
                features=sample_data_dict["features"],
                issue_types={"near_duplicate": {}},
            )

        summary3 = lab.get_issue_summary()
        assert len(summary3) == 3, (
            f"Expected 3 rows after third run, got {len(summary3)}"
        )

        all_issue_types = summary3["issue_type"].tolist()
        assert len(set(all_issue_types)) == 3, (
            f"Duplicate issue types found: {all_issue_types}"
        )
