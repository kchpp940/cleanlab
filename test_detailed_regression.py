"""
Deeper regression tests for Datalab issue detection.
Focus on edge cases and potential bugs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import tempfile
import os
import warnings
from datasets import Dataset, load_from_disk
from sklearn.neighbors import NearestNeighbors

from cleanlab.datalab.datalab import Datalab
from cleanlab.datalab.internal.issue_manager import IssueManager
from cleanlab.datalab.internal.issue_manager_factory import register, REGISTRY
from cleanlab.datalab.internal.task import Task


def create_sample_data():
    np.random.seed(42)
    N = 30
    K = 3

    features = np.vstack([
        np.random.normal(-1, 0.3, (10, 2)),
        np.random.normal(0, 0.3, (10, 2)),
        np.random.normal(1, 0.3, (10, 2)),
    ])
    labels = np.array([0] * 10 + [1] * 10 + [2] * 10)
    label_names = ["cat", "dog", "bird"]

    knn = NearestNeighbors(n_neighbors=10, metric="euclidean").fit(features)
    knn_graph = knn.kneighbors_graph(mode="distance")

    pred_probs = np.random.rand(N, K)
    pred_probs /= pred_probs.sum(axis=1, keepdims=True)

    return {
        "features": features,
        "labels": labels,
        "label_names": label_names,
        "knn_graph": knn_graph,
        "pred_probs": pred_probs,
        "N": N,
        "K": K,
    }


def test_overwrite_warnings():
    """Test that running same issue_type multiple times emits proper warnings."""
    print("\n" + "="*60)
    print("Test: Overwrite warnings for duplicate runs")
    print("="*60)
    
    data = create_sample_data()
    data_dict = {
        "features": data["features"].tolist(),
        "label": [data["label_names"][l] for l in data["labels"]],
    }
    
    lab = Datalab(data=Dataset.from_dict(data_dict), label_name="label")
    
    # First run - no warning expected
    print("First run of label issues:")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        lab.find_issues(
            pred_probs=data["pred_probs"],
            features=data["features"],
            issue_types={"label": {}}
        )
        label_warnings = [str(warning.message) for warning in w 
                         if "Overwriting" in str(warning.message) or "overwriting" in str(warning.message).lower()]
        print(f"  Warnings during first run: {label_warnings}")
    
    first_summary = lab.get_issue_summary().copy()
    first_issues = lab.get_issues().copy()
    first_info_keys = set(lab.get_info("label").keys())
    
    print(f"  issue_types after first run: {first_summary['issue_type'].tolist()}")
    print(f"  issues columns: {first_issues.columns.tolist()}")
    
    # Second run - SHOULD emit overwrite warnings
    print("\nSecond run of label issues (should warn about overwriting):")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        lab.find_issues(
            pred_probs=data["pred_probs"],
            features=data["features"],
            issue_types={"label": {}}
        )
        overwrite_warnings = [str(warning.message) for warning in w 
                             if "Overwriting" in str(warning.message) or "overwriting" in str(warning.message).lower()]
        print(f"  Overwrite warnings: {overwrite_warnings}")
    
    second_summary = lab.get_issue_summary()
    second_issues = lab.get_issues()
    
    print(f"  issue_types after second run: {second_summary['issue_type'].tolist()}")
    print(f"  issues columns: {second_issues.columns.tolist()}")
    
    # Check for duplicates in summary
    issue_types_list = second_summary["issue_type"].tolist()
    has_duplicates = len(issue_types_list) != len(set(issue_types_list))
    print(f"\n[Check] Has duplicate issue_types: {has_duplicates}")
    
    # Check that old columns are not left behind
    expected_label_cols = ['is_label_issue', 'label_score']
    actual_label_cols = [c for c in second_issues.columns if 'label' in c.lower()]
    print(f"[Check] Label-related columns: {actual_label_cols}")
    
    return {
        "has_duplicate_summary_rows": has_duplicates,
        "overwrite_warnings_emitted": len(overwrite_warnings) > 0,
        "num_summary_rows": len(second_summary),
    }


def test_partial_runs_column_persistence():
    """Test that running different issue_types at different times works correctly."""
    print("\n" + "="*60)
    print("Test: Partial runs - column persistence")
    print("="*60)
    
    data = create_sample_data()
    data_dict = {
        "features": data["features"].tolist(),
        "label": [data["label_names"][l] for l in data["labels"]],
    }
    
    lab = Datalab(data=Dataset.from_dict(data_dict), label_name="label")
    
    # Run label first
    print("Step 1: Run only label issues")
    lab.find_issues(
        pred_probs=data["pred_probs"],
        features=data["features"],
        issue_types={"label": {}}
    )
    
    issues_1 = lab.get_issues().copy()
    summary_1 = lab.get_issue_summary().copy()
    health_1 = lab.info["statistics"]["health_score"]
    
    print(f"  issues columns: {issues_1.columns.tolist()}")
    print(f"  issue_types: {summary_1['issue_type'].tolist()}")
    print(f"  health_score: {health_1}")
    
    # Run near_duplicate only
    print("\nStep 2: Run only near_duplicate issues")
    lab.find_issues(
        features=data["features"],
        knn_graph=data["knn_graph"],
        issue_types={"near_duplicate": {}}
    )
    
    issues_2 = lab.get_issues().copy()
    summary_2 = lab.get_issue_summary().copy()
    health_2 = lab.info["statistics"]["health_score"]
    expected_health_2 = summary_2["score"].mean()
    
    print(f"  issues columns: {issues_2.columns.tolist()}")
    print(f"  issue_types: {summary_2['issue_type'].tolist()}")
    print(f"  health_score: {health_2}")
    print(f"  expected health_score (mean): {expected_health_2}")
    print(f"  match: {np.isclose(health_2, expected_health_2)}")
    
    # Check that label columns are still there
    label_cols_present = all(c in issues_2.columns for c in ['is_label_issue', 'label_score'])
    print(f"\n[Check] Label columns still present: {label_cols_present}")
    
    # Re-run label to see if it overwrites properly
    print("\nStep 3: Re-run label issues (should overwrite)")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        lab.find_issues(
            pred_probs=data["pred_probs"],
            features=data["features"],
            issue_types={"label": {}}
        )
        overwrite_warnings = [str(warning.message) for warning in w 
                             if "Overwriting" in str(warning.message)]
        print(f"  Overwrite warnings: {overwrite_warnings}")
    
    issues_3 = lab.get_issues().copy()
    summary_3 = lab.get_issue_summary().copy()
    health_3 = lab.info["statistics"]["health_score"]
    
    print(f"  issues columns: {issues_3.columns.tolist()}")
    print(f"  issue_types: {summary_3['issue_type'].tolist()}")
    print(f"  health_score: {health_3}")
    
    # Check for duplicates
    has_duplicates = len(summary_3['issue_type'].tolist()) != len(set(summary_3['issue_type'].tolist()))
    near_duplicate_cols_present = all(c in issues_3.columns for c in ['is_near_duplicate_issue', 'near_duplicate_score'])
    
    print(f"\n[Check] Has duplicate issue_types: {has_duplicates}")
    print(f"[Check] near_duplicate columns still present: {near_duplicate_cols_present}")
    
    return {
        "label_cols_persist": label_cols_present,
        "has_duplicates": has_duplicates,
        "near_duplicate_cols_persist": near_duplicate_cols_present,
        "health_score_matches_mean": np.isclose(health_2, expected_health_2),
    }


class CustomTestIssueManager(IssueManager):
    """Custom issue manager for testing save/load."""
    issue_name = "custom_regression_test"
    description = "A custom test issue manager for regression testing."
    
    def find_issues(self, custom_threshold: float = 0.5, **_) -> None:
        N = len(self.datalab.data)
        np.random.seed(42)
        scores = np.random.rand(N)
        is_issue = scores < custom_threshold
        
        self.issues = pd.DataFrame({
            f"is_{self.issue_name}_issue": is_issue,
            self.issue_score_key: scores,
        })
        self.summary = self.make_summary(score=float(scores.mean()))
        self.info = self.collect_info(custom_threshold=custom_threshold)
    
    def collect_info(self, custom_threshold: float) -> dict:
        return {
            "average_score": float(self.issues[self.issue_score_key].mean()),
            "custom_threshold": custom_threshold,
            "num_issues": int(self.issues[f"is_{self.issue_name}_issue"].sum()),
        }


def test_save_load_with_custom_issue_manager():
    """Test save/load with custom IssueManager."""
    print("\n" + "="*60)
    print("Test: Save/Load with custom IssueManager")
    print("="*60)
    
    # Register custom issue manager
    register(CustomTestIssueManager, task="classification")
    
    data = create_sample_data()
    data_dict = {
        "features": data["features"].tolist(),
        "label": [data["label_names"][l] for l in data["labels"]],
    }
    original_dataset = Dataset.from_dict(data_dict)
    
    lab = Datalab(data=original_dataset, label_name="label")
    
    # Run both built-in and custom issue managers
    print("Step 1: Run label + custom issues")
    lab.find_issues(
        pred_probs=data["pred_probs"],
        features=data["features"],
        issue_types={
            "label": {},
            "custom_regression_test": {"custom_threshold": 0.3}
        }
    )
    
    original_issues = lab.get_issues().copy()
    original_summary = lab.get_issue_summary().copy()
    original_custom_info = lab.get_info("custom_regression_test").copy()
    original_label_info = lab.get_info("label").copy()
    original_health_score = lab.info["statistics"]["health_score"]
    
    print(f"  issue_types: {original_summary['issue_type'].tolist()}")
    print(f"  issues columns: {original_issues.columns.tolist()}")
    print(f"  custom_info keys: {list(original_custom_info.keys())}")
    print(f"  health_score: {original_health_score}")
    
    # Save to disk
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "saved_lab")
        
        # First save the dataset separately
        data_save_path = os.path.join(tmpdir, "dataset")
        original_dataset.save_to_disk(data_save_path)
        
        # Now save the lab
        lab.save(save_path, force=True)
        
        # Load the dataset back
        loaded_dataset = load_from_disk(data_save_path)
        
        # Load lab with the SAME dataset object (not recreated from dict)
        print("\nStep 2: Load lab from disk")
        try:
            loaded_lab = Datalab.load(save_path, data=loaded_dataset)
            
            # Check what we can access
            print(f"  Loaded successfully!")
            
            try:
                loaded_issues = loaded_lab.get_issues()
                print(f"  get_issues() columns: {loaded_issues.columns.tolist()}")
            except Exception as e:
                print(f"  get_issues() failed: {e}")
            
            try:
                loaded_summary = loaded_lab.get_issue_summary()
                print(f"  get_issue_summary() issue_types: {loaded_summary['issue_type'].tolist()}")
            except Exception as e:
                print(f"  get_issue_summary() failed: {e}")
            
            try:
                loaded_label_info = loaded_lab.get_info("label")
                print(f"  get_info('label') keys: {list(loaded_label_info.keys())}")
            except Exception as e:
                print(f"  get_info('label') failed: {e}")
            
            try:
                loaded_custom_info = loaded_lab.get_info("custom_regression_test")
                print(f"  get_info('custom_regression_test') keys: {list(loaded_custom_info.keys())}")
            except Exception as e:
                print(f"  get_info('custom_regression_test') failed: {e}")
            
            # Check health_score
            try:
                loaded_health_score = loaded_lab.info["statistics"].get("health_score")
                print(f"  health_score (loaded): {loaded_health_score}")
                print(f"  health_score (original): {original_health_score}")
            except Exception as e:
                print(f"  Could not get health_score: {e}")
            
            return {"save_load_successful": True}
            
        except Exception as e:
            print(f"  Load failed: {e}")
            return {"save_load_successful": False, "error": str(e)}


def test_error_message_clarity():
    """Test that error messages are clear when accessing non-computed issue types."""
    print("\n" + "="*60)
    print("Test: Error message clarity")
    print("="*60)
    
    data = create_sample_data()
    data_dict = {
        "features": data["features"].tolist(),
        "label": [data["label_names"][l] for l in data["labels"]],
    }
    
    lab = Datalab(data=Dataset.from_dict(data_dict), label_name="label")
    
    # Don't run any issues yet, or run only some
    lab.find_issues(
        pred_probs=data["pred_probs"],
        features=data["features"],
        issue_types={"label": {}}
    )
    
    print("Test get_issues with non-existent issue type:")
    try:
        lab.get_issues("outlier")
        print("  ERROR: Should have raised ValueError!")
    except ValueError as e:
        error_msg = str(e)
        print(f"  Error message: {error_msg[:150]}...")
        # Check if message is helpful
        has_helpful_keywords = any(kw in error_msg.lower() 
                                   for kw in ["find_issues", "issue type", "not found", "no columns"])
        print(f"  Has helpful keywords: {has_helpful_keywords}")
    
    print("\nTest get_info with non-existent issue type:")
    try:
        lab.get_info("outlier")
        print("  ERROR: Should have raised ValueError!")
    except ValueError as e:
        error_msg = str(e)
        print(f"  Error message: {error_msg[:150]}...")
    
    print("\nTest get_issue_summary with non-existent issue type:")
    try:
        lab.get_issue_summary("outlier")
        print("  ERROR: Should have raised ValueError!")
    except ValueError as e:
        error_msg = str(e)
        print(f"  Error message: {error_msg}")
    
    return {}


def run_all_detailed_tests():
    """Run all detailed regression tests."""
    print("\n" + "#"*60)
    print("DETAILED REGRESSION TESTS")
    print("#"*60)
    
    results = {}
    
    # Test 1: Overwrite warnings
    results["overwrite_warnings"] = test_overwrite_warnings()
    
    # Test 2: Partial runs column persistence
    results["partial_runs"] = test_partial_runs_column_persistence()
    
    # Test 3: Save/Load with custom IssueManager
    results["save_load_custom"] = test_save_load_with_custom_issue_manager()
    
    # Test 4: Error message clarity
    results["error_messages"] = test_error_message_clarity()
    
    # Print summary
    print("\n" + "#"*60)
    print("DETAILED TEST SUMMARY")
    print("#"*60)
    
    for test_name, result in results.items():
        print(f"\n{test_name}:")
        for key, value in result.items():
            print(f"  {key}: {value}")
    
    return results


if __name__ == "__main__":
    run_all_detailed_tests()
