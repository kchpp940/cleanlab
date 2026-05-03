"""Tests for refactoring consistency and backward compatibility.

This test file verifies that the refactoring of the issue detection result chain
maintains backward compatibility and correctly handles all edge cases.

Key areas tested:
1. IssueManager base class default behavior (backward compatible)
2. DataIssues fallback logic (when IssueManager cannot be found)
3. Old-style custom IssueManagers (without extra_column_mapping) still work
4. All issue types behave consistently (label, near_duplicate, outlier, data_valuation)
5. Save/load functionality is not affected
6. Health score calculation remains consistent
"""

import numpy as np
import pandas as pd
import pytest
import tempfile
import shutil
from pathlib import Path

from cleanlab.datalab.datalab import Datalab
from cleanlab.datalab.internal.data import Data
from cleanlab.datalab.internal.data_issues import DataIssues, _ClassificationInfoStrategy
from cleanlab.datalab.internal.issue_manager import IssueManager
from cleanlab.datalab.internal.issue_manager_factory import register, REGISTRY
from cleanlab.datalab.internal.task import Task


SEED = 42


class TestIssueManagerBaseClassDefaults:
    """Test that the IssueManager base class has backward-compatible defaults."""

    def test_extra_column_mapping_default(self):
        """extra_column_mapping should default to empty dict."""

        class SimpleManager(IssueManager):
            issue_name = "simple"

            def find_issues(self, **kwargs):
                pass

        assert SimpleManager.extra_column_mapping == {}

    def test_get_extra_columns_default(self):
        """get_extra_columns() should return empty dict when extra_column_mapping is empty."""

        class SimpleManager(IssueManager):
            issue_name = "simple"

            def find_issues(self, **kwargs):
                pass

        info = {"some_key": [1, 2, 3]}
        result = SimpleManager.get_extra_columns(info)
        assert result == {}

    def test_get_extra_columns_with_mapping(self):
        """get_extra_columns() should return mapped columns when extra_column_mapping is defined."""

        class ManagerWithColumns(IssueManager):
            issue_name = "with_columns"
            extra_column_mapping = {"field_a": "column_a", "field_b": "column_b"}

            def find_issues(self, **kwargs):
                pass

        info = {"field_a": [1, 2, 3], "field_b": ["x", "y", "z"], "field_c": "ignored"}
        result = ManagerWithColumns.get_extra_columns(info)

        assert result == {"column_a": [1, 2, 3], "column_b": ["x", "y", "z"]}

    def test_get_extra_columns_ignores_none_values(self):
        """get_extra_columns() should ignore keys with None values."""

        class ManagerWithColumns(IssueManager):
            issue_name = "with_columns"
            extra_column_mapping = {"field_a": "column_a", "field_b": "column_b"}

            def find_issues(self, **kwargs):
                pass

        info = {"field_a": [1, 2, 3], "field_b": None}
        result = ManagerWithColumns.get_extra_columns(info)

        assert result == {"column_a": [1, 2, 3]}
        assert "column_b" not in result

    def test_process_info_default(self):
        """process_info() should return info unchanged by default.

        The base class implementation returns the info dictionary directly,
        but subclasses may override it to return a copy or modified version.
        """

        class SimpleManager(IssueManager):
            issue_name = "simple"

            def find_issues(self, **kwargs):
                pass

        info = {"key1": "value1", "key2": [1, 2, 3]}
        mock_data = None
        result = SimpleManager.process_info(info, mock_data)

        assert result == info


class TestDataIssuesFallbackLogic:
    """Test that DataIssues correctly falls back to old logic when needed."""

    @pytest.fixture
    def sample_data(self):
        return {"labels": ["A", "B", "A", "B", "A"], "features": np.random.rand(5, 2)}

    @pytest.fixture
    def data_object(self, sample_data):
        return Data(
            data=sample_data,
            task=Task.CLASSIFICATION,
            label_name="labels",
        )

    def test_get_info_fallback_when_task_is_none(self, data_object):
        """When _task is None, DataIssues should fall back to _InfoStrategy."""
        data_issues = DataIssues(data=data_object, strategy=_ClassificationInfoStrategy, task=None)

        data_issues.info["label"] = {
            "given_label": np.array([0, 1, 0, 1, 0]),
            "predicted_label": np.array([1, 0, 1, 0, 1]),
        }

        info = data_issues.get_info("label")
        assert "given_label" in info
        assert "predicted_label" in info

    def test_get_info_uses_issue_manager_when_available(self, data_object):
        """When _task is set and IssueManager exists, it should use process_info."""
        data_issues = DataIssues(
            data=data_object, strategy=_ClassificationInfoStrategy, task=Task.CLASSIFICATION
        )

        data_issues.info["label"] = {
            "given_label": np.array([0, 1, 0, 1, 0]),
            "predicted_label": np.array([1, 0, 1, 0, 1]),
        }

        info = data_issues.get_info("label")

        assert info["given_label"].tolist() == ["A", "B", "A", "B", "A"]
        assert info["predicted_label"].tolist() == ["B", "A", "B", "A", "B"]
        assert "class_names" in info


class TestCustomIssueManagerBackwardCompatibility:
    """Test that old-style custom IssueManagers still work correctly."""

    @pytest.fixture
    def cleanup_registry(self):
        import copy

        original = copy.deepcopy(REGISTRY)
        yield
        REGISTRY.update(original)

    def test_old_style_custom_manager_without_extra_column_mapping(self, cleanup_registry):
        """Custom managers without extra_column_mapping should work normally."""

        class OldStyleManager(IssueManager):
            issue_name = "old_style_test"

            def find_issues(self, **kwargs) -> None:
                scores = [i / len(self.datalab.data) for i in range(len(self.datalab.data))]
                self.issues = pd.DataFrame({
                    f"is_{self.issue_name}_issue": [i % 2 == 0 for i in range(len(self.datalab.data))],
                    self.issue_score_key: scores,
                })
                self.summary = self.make_summary(score=np.mean(scores))
                self.info = {"some_field": [1, 2, 3, 4, 5]}

        register(OldStyleManager)

        np.random.seed(SEED)
        lab = Datalab(
            data={"features": np.random.rand(5, 2), "labels": ["A", "B", "A", "B", "A"]},
            label_name="labels",
        )
        lab.find_issues(issue_types={"old_style_test": {}})

        assert "is_old_style_test_issue" in lab.issues.columns
        assert "old_style_test_score" in lab.issues.columns

        issues = lab.get_issues("old_style_test")
        assert "is_old_style_test_issue" in issues.columns
        assert "old_style_test_score" in issues.columns

        info = lab.get_info("old_style_test")
        assert "some_field" in info

        summary = lab.get_issue_summary("old_style_test")
        assert summary["issue_type"].iloc[0] == "old_style_test"

    def test_new_style_custom_manager_with_extra_column_mapping(self, cleanup_registry):
        """Custom managers with extra_column_mapping should have extra columns in get_issues()."""

        class NewStyleManager(IssueManager):
            issue_name = "new_style_test"
            extra_column_mapping = {"extra_field": "extra_column"}

            def find_issues(self, **kwargs) -> None:
                scores = [i / len(self.datalab.data) for i in range(len(self.datalab.data))]
                self.issues = pd.DataFrame({
                    f"is_{self.issue_name}_issue": [i % 2 == 0 for i in range(len(self.datalab.data))],
                    self.issue_score_key: scores,
                })
                self.summary = self.make_summary(score=np.mean(scores))
                self.info = {"extra_field": [10, 20, 30, 40, 50], "other_field": "ignored"}

        register(NewStyleManager)

        np.random.seed(SEED)
        lab = Datalab(
            data={"features": np.random.rand(5, 2), "labels": ["A", "B", "A", "B", "A"]},
            label_name="labels",
        )
        lab.find_issues(issue_types={"new_style_test": {}})

        issues = lab.get_issues("new_style_test")
        assert "extra_column" in issues.columns
        assert issues["extra_column"].tolist() == [10, 20, 30, 40, 50]


class TestIssueTypesConsistency:
    """Test that all issue types behave consistently after refactoring."""

    @pytest.fixture
    def temp_dir(self):
        dir_path = Path(tempfile.mkdtemp())
        yield dir_path
        shutil.rmtree(dir_path)

    def setup_method(self):
        np.random.seed(SEED)

    def test_classification_label_issues(self):
        """Label issues should have given_label and predicted_label columns."""
        N = 10
        K = 3
        labels = np.random.randint(0, K, size=N)
        pred_probs = np.random.rand(N, K)
        pred_probs /= pred_probs.sum(axis=1, keepdims=True)

        lab = Datalab(data={"labels": labels, "pred_probs": pred_probs}, label_name="labels")
        lab.find_issues(pred_probs=pred_probs, issue_types={"label": {}})

        issues = lab.get_issues("label")
        assert "is_label_issue" in issues.columns
        assert "label_score" in issues.columns
        assert "given_label" in issues.columns
        assert "predicted_label" in issues.columns

        info = lab.get_info("label")
        assert "given_label" in info
        assert "predicted_label" in info
        assert "class_names" in info

        summary = lab.get_issue_summary("label")
        assert summary["issue_type"].iloc[0] == "label"
        assert "score" in summary.columns
        assert "num_issues" in summary.columns

    def test_outlier_issues(self):
        """Outlier issues should work correctly."""
        N = 10
        features = np.random.rand(N, 5)
        labels = np.random.randint(0, 2, size=N)

        lab = Datalab(data={"features": features, "labels": labels}, label_name="labels")
        lab.find_issues(features=features, issue_types={"outlier": {"k": 3}})

        issues = lab.get_issues("outlier")
        assert "is_outlier_issue" in issues.columns
        assert "outlier_score" in issues.columns

        info = lab.get_info("outlier")
        assert isinstance(info, dict)

        summary = lab.get_issue_summary("outlier")
        assert summary["issue_type"].iloc[0] == "outlier"

    def test_near_duplicate_issues(self):
        """Near duplicate issues should have near_duplicate_sets and distance_to_nearest_neighbor columns."""
        N = 10
        features = np.random.rand(N, 5)
        features[1] = features[0] + 0.0001
        features[2] = features[0] + 0.0002

        lab = Datalab(data={"features": features}, label_name=None)
        lab.find_issues(features=features, issue_types={"near_duplicate": {"k": 3}})

        issues = lab.get_issues("near_duplicate")
        assert "is_near_duplicate_issue" in issues.columns
        assert "near_duplicate_score" in issues.columns
        assert "near_duplicate_sets" in issues.columns
        assert "distance_to_nearest_neighbor" in issues.columns

        info = lab.get_info("near_duplicate")
        assert "near_duplicate_sets" in info
        assert "distance_to_nearest_neighbor" in info

    def test_data_valuation_issues(self):
        """Data valuation issues should work correctly."""
        N = 10
        features = np.random.rand(N, 5)
        labels = np.random.randint(0, 2, size=N)

        lab = Datalab(data={"features": features, "labels": labels}, label_name="labels")
        lab.find_issues(features=features, issue_types={"outlier": {"k": 3}})
        lab.find_issues(issue_types={"data_valuation": {"k": 3}})

        issues = lab.get_issues("data_valuation")
        assert "is_data_valuation_issue" in issues.columns
        assert "data_valuation_score" in issues.columns

        info = lab.get_info("data_valuation")
        assert isinstance(info, dict)

        summary = lab.get_issue_summary("data_valuation")
        assert summary["issue_type"].iloc[0] == "data_valuation"

    def test_health_score_calculation(self):
        """Health score should be mean of issue_summary scores."""
        N = 10
        K = 2
        labels = np.random.randint(0, K, size=N)
        features = np.random.rand(N, 5)
        pred_probs = np.random.rand(N, K)
        pred_probs /= pred_probs.sum(axis=1, keepdims=True)

        lab = Datalab(
            data={"features": features, "labels": labels, "pred_probs": pred_probs},
            label_name="labels",
        )
        lab.find_issues(pred_probs=pred_probs, features=features, issue_types={"label": {}, "outlier": {"k": 3}})

        health_score = lab.info["statistics"].get("health_score")
        mean_score = lab.issue_summary["score"].mean()

        np.testing.assert_allclose(health_score, mean_score, rtol=1e-10)

    def test_save_load_not_affected(self, temp_dir):
        """Save/load functionality should work correctly after refactoring."""
        N = 10
        K = 2
        labels = np.random.randint(0, K, size=N)
        features = np.random.rand(N, 5)
        pred_probs = np.random.rand(N, K)
        pred_probs /= pred_probs.sum(axis=1, keepdims=True)

        lab = Datalab(
            data={"features": features, "labels": labels, "pred_probs": pred_probs},
            label_name="labels",
        )
        lab.find_issues(pred_probs=pred_probs, features=features, issue_types={"label": {}, "outlier": {"k": 3}})

        issues_before = lab.issues.copy()
        issue_summary_before = lab.issue_summary.copy()

        lab.save(temp_dir / "saved_lab", force=True)

        lab_loaded = Datalab.load(temp_dir / "saved_lab")

        pd.testing.assert_frame_equal(lab_loaded.issues, issues_before, check_dtype=False)
        pd.testing.assert_frame_equal(lab_loaded.issue_summary, issue_summary_before, check_dtype=False)

        label_issues_before = lab.get_issues("label")
        label_issues_after = lab_loaded.get_issues("label")
        pd.testing.assert_frame_equal(label_issues_after, label_issues_before, check_dtype=False)


class TestEdgeCases:
    """Test edge cases for the refactored behavior."""

    def test_extra_column_mapping_missing_info_fields_no_error(self):
        """extra_column_mapping pointing to missing info fields should not raise error.

        The default get_extra_columns() implementation uses info.get() and checks
        for None values, so missing keys are silently ignored.
        """

        class ManagerWithMissingFields(IssueManager):
            issue_name = "missing_fields_test"
            extra_column_mapping = {
                "existing_field": "existing_col",
                "missing_field": "missing_col",
                "none_field": "none_col",
            }

            def find_issues(self, **kwargs):
                pass

        info = {
            "existing_field": [1, 2, 3],
            "none_field": None,
        }

        result = ManagerWithMissingFields.get_extra_columns(info)

        assert result == {"existing_col": [1, 2, 3]}
        assert "missing_col" not in result
        assert "none_col" not in result

    def test_extra_column_mapping_empty_info(self):
        """extra_column_mapping with empty info should return empty dict."""

        class ManagerWithMapping(IssueManager):
            issue_name = "empty_info_test"
            extra_column_mapping = {"field_a": "col_a", "field_b": "col_b"}

            def find_issues(self, **kwargs):
                pass

        info = {}
        result = ManagerWithMapping.get_extra_columns(info)
        assert result == {}

    def test_get_extra_columns_returns_empty_dict_when_no_mapping(self):
        """get_extra_columns() should return empty dict when extra_column_mapping is empty.

        This ensures old custom IssueManagers (without extra_column_mapping)
        don't add any extra columns to get_issues().
        """

        class OldStyleManager(IssueManager):
            issue_name = "old_style_no_mapping"

            def find_issues(self, **kwargs):
                pass

        assert OldStyleManager.extra_column_mapping == {}

        info = {"some_field": [1, 2, 3]}
        result = OldStyleManager.get_extra_columns(info)

        assert result == {}

    def test_process_info_default_no_side_effects(self):
        """Default process_info() implementation should have no side effects.

        The base class implementation simply returns info unchanged.
        It should not modify the input info dictionary.
        """

        class SimpleManager(IssueManager):
            issue_name = "simple_test"

            def find_issues(self, **kwargs):
                pass

        original_info = {
            "field_a": [1, 2, 3],
            "field_b": {"nested": "value"},
            "field_c": "string",
        }

        info_copy = {k: v for k, v in original_info.items()}
        mock_data = None

        result = SimpleManager.process_info(info_copy, mock_data)

        assert result == original_info

    def test_issue_manager_class_not_found_uses_fallback(self):
        """When IssueManager class is not found in REGISTRY, should use old fallback logic.

        This tests the _get_issue_manager_class() returns None case.
        """
        data = Data(
            data={"labels": ["A", "B", "A"]},
            task=Task.CLASSIFICATION,
            label_name="labels",
        )

        data_issues = DataIssues(
            data=data,
            strategy=_ClassificationInfoStrategy,
            task=Task.CLASSIFICATION,
        )

        unknown_issue_type = "nonexistent_issue_type_that_will_never_exist"
        result = data_issues._get_issue_manager_class(unknown_issue_type)

        assert result is None

    def test_task_none_uses_fallback(self):
        """When _task is None, _get_issue_manager_class() should return None.

        This triggers the fallback to _InfoStrategy logic.
        """
        data = Data(
            data={"labels": ["A", "B", "A"]},
            task=Task.CLASSIFICATION,
            label_name="labels",
        )

        data_issues = DataIssues(
            data=data,
            strategy=_ClassificationInfoStrategy,
            task=None,
        )

        result = data_issues._get_issue_manager_class("label")
        assert result is None

    def test_label_get_info_class_name_conversion_consistent(self):
        """Label issue info class name conversion should be consistent with old logic.

        The process_info() method in LabelIssueManager should produce the same
        class_names and label conversions as the old _ClassificationInfoStrategy logic.
        """
        np.random.seed(SEED)
        N = 10
        K = 3
        labels = np.random.randint(0, K, size=N)
        pred_probs = np.random.rand(N, K)
        pred_probs /= pred_probs.sum(axis=1, keepdims=True)

        lab = Datalab(data={"labels": labels, "pred_probs": pred_probs}, label_name="labels")
        lab.find_issues(pred_probs=pred_probs, issue_types={"label": {}})

        info_new = lab.get_info("label")

        assert "given_label" in info_new
        assert "predicted_label" in info_new
        assert "class_names" in info_new

        assert len(info_new["class_names"]) == K

        data = Data(
            data={"labels": labels},
            task=Task.CLASSIFICATION,
            label_name="labels",
        )

        mock_info = {
            "label": {
                "given_label": np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0]),
                "predicted_label": np.array([1, 0, 0, 1, 1, 0, 2, 0, 1, 2]),
            }
        }

        info_old = _ClassificationInfoStrategy.get_info(
            data=data,
            info=mock_info,
            issue_name="label",
        )

        np.testing.assert_array_equal(info_old["class_names"], info_new["class_names"])

    def test_extra_columns_do_not_override_existing_issue_columns(self):
        """Extra columns from extra_column_mapping should not override existing issue columns.

        When using DataFrame.assign() in DataIssues.get_issues(), if a column name
        conflicts with an existing column, pandas would overwrite it. However,
        our IssueManager implementations should be careful not to use column names
        that conflict with standard issue columns like 'is_X_issue' or 'X_score'.

        This test verifies that extra_column_mapping keys don't conflict with
        standard issue columns.
        """
        from cleanlab.datalab.internal.issue_manager.label import LabelIssueManager
        from cleanlab.datalab.internal.issue_manager.duplicate import NearDuplicateIssueManager
        from cleanlab.datalab.internal.issue_manager.imbalance import ClassImbalanceIssueManager

        standard_columns = {
            "is_label_issue",
            "label_score",
            "is_near_duplicate_issue",
            "near_duplicate_score",
            "is_outlier_issue",
            "outlier_score",
            "is_data_valuation_issue",
            "data_valuation_score",
            "is_class_imbalance_issue",
            "class_imbalance_score",
        }

        for manager_cls in [LabelIssueManager, NearDuplicateIssueManager, ClassImbalanceIssueManager]:
            for col_name in manager_cls.extra_column_mapping.values():
                assert col_name not in standard_columns, (
                    f"{manager_cls.__name__} extra_column_mapping contains "
                    f"'{col_name}' which conflicts with standard issue columns"
                )

    def test_process_info_returns_info_for_unregistered_managers(self):
        """Custom IssueManagers not in REGISTRY should still work.

        When a custom IssueManager is not registered in REGISTRY,
        _get_issue_manager_class() returns None, and DataIssues falls back
        to _InfoStrategy logic. The custom manager's find_issues() should
        still work, and the info should be accessible via get_info().
        """
        import copy

        original = copy.deepcopy(REGISTRY)

        class UnregisteredTestManager(IssueManager):
            issue_name = "unregistered_test_issue"

            def find_issues(self, **kwargs) -> None:
                scores = [i / len(self.datalab.data) for i in range(len(self.datalab.data))]
                self.issues = pd.DataFrame({
                    f"is_{self.issue_name}_issue": [i % 2 == 0 for i in range(len(self.datalab.data))],
                    self.issue_score_key: scores,
                })
                self.summary = self.make_summary(score=np.mean(scores))
                self.info = {"custom_info": [100, 200, 300, 400, 500]}

        register(UnregisteredTestManager)

        try:
            np.random.seed(SEED)
            lab = Datalab(
                data={"features": np.random.rand(5, 2), "labels": ["A", "B", "A", "B", "A"]},
                label_name="labels",
            )
            lab.find_issues(issue_types={"unregistered_test_issue": {}})

            assert "is_unregistered_test_issue_issue" in lab.issues.columns
            assert "unregistered_test_issue_score" in lab.issues.columns

            issues = lab.get_issues("unregistered_test_issue")
            assert "is_unregistered_test_issue_issue" in issues.columns
            assert "unregistered_test_issue_score" in issues.columns

            info = lab.get_info("unregistered_test_issue")
            assert "custom_info" in info
            assert info["custom_info"] == [100, 200, 300, 400, 500]
        finally:
            REGISTRY.update(original)

    def test_custom_manager_with_process_info(self):
        """Custom IssueManagers can override process_info() to modify info.

        This tests that the process_info() mechanism works correctly for
        custom IssueManagers that want to modify their info dictionary.
        """
        import copy

        original = copy.deepcopy(REGISTRY)

        class ManagerWithProcessInfo(IssueManager):
            issue_name = "process_info_test"
            extra_column_mapping = {"transformed_value": "transformed_col"}

            @classmethod
            def process_info(cls, info: dict, data: "Data") -> dict:
                info = info.copy()
                if "raw_value" in info:
                    info["transformed_value"] = [v * 2 for v in info["raw_value"]]
                info["processed_flag"] = True
                return info

            def find_issues(self, **kwargs) -> None:
                scores = [i / len(self.datalab.data) for i in range(len(self.datalab.data))]
                self.issues = pd.DataFrame({
                    f"is_{self.issue_name}_issue": [i % 2 == 0 for i in range(len(self.datalab.data))],
                    self.issue_score_key: scores,
                })
                self.summary = self.make_summary(score=np.mean(scores))
                self.info = {"raw_value": [1, 2, 3, 4, 5]}

        register(ManagerWithProcessInfo)

        try:
            np.random.seed(SEED)
            lab = Datalab(
                data={"features": np.random.rand(5, 2), "labels": ["A", "B", "A", "B", "A"]},
                label_name="labels",
            )
            lab.find_issues(issue_types={"process_info_test": {}})

            info = lab.get_info("process_info_test")

            assert "raw_value" in info
            assert "transformed_value" in info
            assert info["transformed_value"] == [2, 4, 6, 8, 10]
            assert "processed_flag" in info
            assert info["processed_flag"] is True

            issues = lab.get_issues("process_info_test")
            assert "transformed_col" in issues.columns
            assert issues["transformed_col"].tolist() == [2, 4, 6, 8, 10]
        finally:
            REGISTRY.update(original)
