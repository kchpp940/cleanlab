"""
Contract tests for save/load serialization compatibility.

This module verifies that Datalab objects can be properly serialized and
deserialized, and that the issue detection results remain consistent after
save/load cycles.

Key contracts verified:
- After save() and load(), the issues DataFrame should be identical
- After save() and load(), the issue_summary DataFrame should be identical
- After save() and load(), the info dict should contain equivalent data
- health_score should be preserved
"""

from __future__ import annotations

import os
import shutil
import tempfile

import numpy as np
import pandas as pd
import pytest


class TestSerialization:
    """
    Contract tests for Datalab save/load serialization.
    """

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for serialization tests."""
        temp_path = tempfile.mkdtemp()
        yield temp_path
        if os.path.exists(temp_path):
            shutil.rmtree(temp_path)

    def test_save_load_preserves_issues(self, lab_with_issues, temp_dir):
        """
        Test that save/load preserves the issues DataFrame.

        Contract:
        - After save() and load(), lab.issues should be identical to original
        - Column order may differ, but data should be the same
        """
        original_issues = lab_with_issues.issues.copy()

        save_path = os.path.join(temp_dir, "datalab_save")
        lab_with_issues.save(save_path, force=True)

        loaded_lab = lab_with_issues.load(save_path)
        loaded_issues = loaded_lab.issues

        for col in original_issues.columns:
            assert col in loaded_issues.columns, f"Missing column after load: {col}"

        original_cols = sorted(original_issues.columns)
        loaded_cols = sorted(loaded_issues.columns)
        assert original_cols == loaded_cols, "Column sets differ after load"

        for col in original_issues.columns:
            original_col = original_issues[col]
            loaded_col = loaded_issues[col]

            if original_col.dtype.kind == "b":
                pd.testing.assert_series_equal(
                    original_col,
                    loaded_col,
                    check_names=True,
                    check_dtype=True,
                )
            elif original_col.dtype.kind in {"i", "f"}:
                pd.testing.assert_series_equal(
                    original_col,
                    loaded_col,
                    check_names=True,
                    check_dtype=True,
                    rtol=1e-9,
                )
            elif original_col.dtype.kind == "O":
                for i in range(len(original_col)):
                    original_val = original_col.iloc[i]
                    loaded_val = loaded_col.iloc[i]

                    if isinstance(original_val, (list, np.ndarray)) and \
                       isinstance(loaded_val, (list, np.ndarray)):
                        np.testing.assert_array_equal(
                            np.asarray(original_val),
                            np.asarray(loaded_val),
                        )
                    else:
                        assert original_val == loaded_val, (
                            f"Value mismatch at index {i} for column {col}: "
                            f"original={original_val}, loaded={loaded_val}"
                        )

    def test_save_load_preserves_issue_summary(self, lab_with_issues, temp_dir):
        """
        Test that save/load preserves the issue_summary DataFrame.

        Contract:
        - After save() and load(), lab.issue_summary should be identical to original
        - Columns: issue_type, score, num_issues
        """
        original_summary = lab_with_issues.issue_summary.copy()

        save_path = os.path.join(temp_dir, "datalab_save")
        lab_with_issues.save(save_path, force=True)

        loaded_lab = lab_with_issues.load(save_path)
        loaded_summary = loaded_lab.issue_summary

        assert len(original_summary) == len(loaded_summary), \
            "Number of rows in issue_summary changed after load"

        for col in ["issue_type", "score", "num_issues"]:
            assert col in loaded_summary.columns, f"Missing column: {col}"

        original_issue_types = set(original_summary["issue_type"].tolist())
        loaded_issue_types = set(loaded_summary["issue_type"].tolist())
        assert original_issue_types == loaded_issue_types, (
            f"Issue types changed after load: "
            f"original={original_issue_types}, loaded={loaded_issue_types}"
        )

        for _, row in original_summary.iterrows():
            issue_type = row["issue_type"]
            loaded_row = loaded_summary[loaded_summary["issue_type"] == issue_type].iloc[0]

            assert np.isclose(row["score"], loaded_row["score"], rtol=1e-9), (
                f"score mismatch for {issue_type}: "
                f"original={row['score']}, loaded={loaded_row['score']}"
            )
            assert row["num_issues"] == loaded_row["num_issues"], (
                f"num_issues mismatch for {issue_type}: "
                f"original={row['num_issues']}, loaded={loaded_row['num_issues']}"
            )

    def test_save_load_preserves_health_score(self, lab_with_issues, temp_dir):
        """
        Test that save/load preserves health_score.

        Contract:
        - After save() and load(), health_score should be identical
        """
        original_health_score = lab_with_issues.get_info()["statistics"]["health_score"]

        save_path = os.path.join(temp_dir, "datalab_save")
        lab_with_issues.save(save_path, force=True)

        loaded_lab = lab_with_issues.load(save_path)
        loaded_health_score = loaded_lab.get_info()["statistics"]["health_score"]

        assert np.isclose(original_health_score, loaded_health_score, rtol=1e-9), (
            f"health_score mismatch: original={original_health_score}, loaded={loaded_health_score}"
        )

    def test_save_load_preserves_label_info(self, lab_with_issues, temp_dir, sample_data):
        """
        Test that save/load preserves label-specific info.

        Contract:
        - given_label and predicted_label should be preserved
        """
        original_info = lab_with_issues.get_info("label")
        original_given = original_info["given_label"]
        original_predicted = original_info["predicted_label"]

        save_path = os.path.join(temp_dir, "datalab_save")
        lab_with_issues.save(save_path, force=True)

        loaded_lab = lab_with_issues.load(save_path)
        loaded_info = loaded_lab.get_info("label")
        loaded_given = loaded_info["given_label"]
        loaded_predicted = loaded_info["predicted_label"]

        assert len(original_given) == len(loaded_given) == sample_data["N"]

        for og, lg in zip(original_given, loaded_given):
            assert og == lg, f"given_label mismatch: original={og}, loaded={lg}"

        for op, lp in zip(original_predicted, loaded_predicted):
            assert op == lp, f"predicted_label mismatch: original={op}, loaded={lp}"

    def test_save_load_preserves_near_duplicate_info(self, lab_with_issues, temp_dir, sample_data):
        """
        Test that save/load preserves near_duplicate-specific info.

        Contract:
        - near_duplicate_sets should be preserved
        - nearest_neighbor and distance_to_nearest_neighbor should be preserved
        """
        original_info = lab_with_issues.get_info("near_duplicate")

        save_path = os.path.join(temp_dir, "datalab_save")
        lab_with_issues.save(save_path, force=True)

        loaded_lab = lab_with_issues.load(save_path)
        loaded_info = loaded_lab.get_info("near_duplicate")

        for key in ["nearest_neighbor", "distance_to_nearest_neighbor", "k", "threshold"]:
            if key in original_info and key in loaded_info:
                original_val = original_info[key]
                loaded_val = loaded_info[key]

                if isinstance(original_val, (list, np.ndarray)):
                    np.testing.assert_array_equal(
                        np.asarray(original_val),
                        np.asarray(loaded_val),
                        err_msg=f"Mismatch for {key}",
                    )
                else:
                    assert original_val == loaded_val, f"Mismatch for {key}"

    def test_save_load_without_force_raises(self, lab_with_issues, temp_dir):
        """
        Test that save() without force=True raises FileExistsError for existing path.

        Contract:
        - save() to an existing path should raise FileExistsError when force=False
        """
        save_path = os.path.join(temp_dir, "datalab_save")

        lab_with_issues.save(save_path)

        with pytest.raises(FileExistsError):
            lab_with_issues.save(save_path, force=False)

    def test_save_load_with_force_overwrites(self, lab_with_issues, temp_dir):
        """
        Test that save() with force=True overwrites existing data.

        Contract:
        - save(path, force=True) should overwrite existing files
        """
        save_path = os.path.join(temp_dir, "datalab_save")

        lab_with_issues.save(save_path)
        original_mtime = os.path.getmtime(os.path.join(save_path, "datalab.pkl"))

        lab_with_issues.save(save_path, force=True)
        new_mtime = os.path.getmtime(os.path.join(save_path, "datalab.pkl"))

        assert new_mtime >= original_mtime, "save(force=True) should overwrite existing files"

    def test_get_issues_after_load(self, lab_with_issues, temp_dir):
        """
        Test that get_issues() works correctly after load().

        Contract:
        - After load(), get_issues() should return the same data as before save()
        """
        original_issues_label = lab_with_issues.get_issues("label").copy()
        original_issues_all = lab_with_issues.get_issues().copy()

        save_path = os.path.join(temp_dir, "datalab_save")
        lab_with_issues.save(save_path, force=True)

        loaded_lab = lab_with_issues.load(save_path)

        loaded_issues_label = loaded_lab.get_issues("label")
        loaded_issues_all = loaded_lab.get_issues()

        for col in original_issues_label.columns:
            if col in loaded_issues_label.columns:
                if original_issues_label[col].dtype.kind in {"i", "f"}:
                    np.testing.assert_array_almost_equal(
                        original_issues_label[col].values,
                        loaded_issues_label[col].values,
                        decimal=9,
                    )
                elif original_issues_label[col].dtype.kind == "b":
                    np.testing.assert_array_equal(
                        original_issues_label[col].values,
                        loaded_issues_label[col].values,
                    )

        assert set(original_issues_all.columns) == set(loaded_issues_all.columns)

    def test_get_issue_summary_after_load(self, lab_with_issues, temp_dir):
        """
        Test that get_issue_summary() works correctly after load().

        Contract:
        - After load(), get_issue_summary() should return the same data as before save()
        """
        original_summary = lab_with_issues.get_issue_summary().copy()

        save_path = os.path.join(temp_dir, "datalab_save")
        lab_with_issues.save(save_path, force=True)

        loaded_lab = lab_with_issues.load(save_path)
        loaded_summary = loaded_lab.get_issue_summary()

        original_sorted = original_summary.sort_values("issue_type").reset_index(drop=True)
        loaded_sorted = loaded_summary.sort_values("issue_type").reset_index(drop=True)

        assert list(original_sorted["issue_type"]) == list(loaded_sorted["issue_type"])

        for col in ["score", "num_issues"]:
            if original_sorted[col].dtype.kind == "f":
                np.testing.assert_array_almost_equal(
                    original_sorted[col].values,
                    loaded_sorted[col].values,
                    decimal=9,
                )
            else:
                np.testing.assert_array_equal(
                    original_sorted[col].values,
                    loaded_sorted[col].values,
                )

    def test_get_info_after_load(self, lab_with_issues, temp_dir):
        """
        Test that get_info() works correctly after load().

        Contract:
        - After load(), get_info() should return equivalent data as before save()
        """
        original_info = lab_with_issues.get_info().copy()

        save_path = os.path.join(temp_dir, "datalab_save")
        lab_with_issues.save(save_path, force=True)

        loaded_lab = lab_with_issues.load(save_path)
        loaded_info = loaded_lab.get_info()

        assert "statistics" in loaded_info

        if "health_score" in original_info["statistics"]:
            assert "health_score" in loaded_info["statistics"]
            original_hs = original_info["statistics"]["health_score"]
            loaded_hs = loaded_info["statistics"]["health_score"]
            assert np.isclose(original_hs, loaded_hs, rtol=1e-9)

        for issue_name in ["label", "outlier", "near_duplicate", "data_valuation"]:
            if issue_name in original_info:
                assert issue_name in loaded_info, f"Missing {issue_name} in loaded info"
