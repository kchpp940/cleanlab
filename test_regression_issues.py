"""
Test script to reproduce regression issues in Datalab issue detection result chain.

Test scenarios:
1. Same issue_type run multiple times
2. Partial issue types run first, then access missing types
3. Label class name conversion
4. near_duplicate extra columns
5. data_valuation score range
6. health_score consistency
7. Custom IssueManager save/load consistency
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import tempfile
import os
from datasets import Dataset
from sklearn.neighbors import NearestNeighbors

from cleanlab.datalab.datalab import Datalab
from cleanlab.datalab.internal.issue_manager import IssueManager
from cleanlab.datalab.internal.issue_manager_factory import register
from cleanlab.datalab.internal.task import Task


def create_sample_data():
    """Create sample data for testing."""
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


def test_1_duplicate_runs():
    """Test 1: Same issue_type run multiple times.
    
    Expected behavior:
    - No duplicate rows in issue_summary
    - Old columns should be properly overwritten
    - health_score should use latest scores
    """
    print("\n" + "="*60)
    print("Test 1: Same issue_type run multiple times")
    print("="*60)
    
    data = create_sample_data()
    data_dict = {
        "features": data["features"].tolist(),
        "label": [data["label_names"][l] for l in data["labels"]],
    }
    
    lab = Datalab(data=Dataset.from_dict(data_dict), label_name="label")
    
    # First run
    lab.find_issues(
        pred_probs=data["pred_probs"],
        features=data["features"],
        issue_types={"label": {}}
    )
    
    first_summary = lab.get_issue_summary().copy()
    first_health_score = lab.info["statistics"]["health_score"]
    print(f"First run - issue_types: {first_summary['issue_type'].tolist()}")
    print(f"First run - num rows: {len(first_summary)}")
    print(f"First run - health_score: {first_health_score}")
    
    # Second run (same issue type)
    lab.find_issues(
        pred_probs=data["pred_probs"],
        features=data["features"],
        issue_types={"label": {}}
    )
    
    second_summary = lab.get_issue_summary()
    second_health_score = lab.info["statistics"]["health_score"]
    print(f"\nSecond run - issue_types: {second_summary['issue_type'].tolist()}")
    print(f"Second run - num rows: {len(second_summary)}")
    print(f"Second run - health_score: {second_health_score}")
    
    # Check for duplicates
    issue_types = second_summary["issue_type"].tolist()
    has_duplicates = len(issue_types) != len(set(issue_types))
    
    print(f"\n[Check] Has duplicate issue_types in summary: {has_duplicates}")
    print(f"[Check] issue_types list: {issue_types}")
    
    # Check issues DataFrame columns
    issues = lab.get_issues()
    label_cols = [c for c in issues.columns if "label" in c]
    print(f"[Check] Label-related columns in issues: {label_cols}")
    
    return {
        "has_duplicate_summary_rows": has_duplicates,
        "summary_rows_count": len(second_summary),
        "health_score_updated": second_health_score == second_summary["score"].mean(),
    }


def test_2_partial_issue_types():
    """Test 2: Partial issue types run first, then access missing types.
    
    Expected behavior:
    - Clear error messages when accessing non-computed issue types
    - health_score should reflect only computed issue types
    """
    print("\n" + "="*60)
    print("Test 2: Partial issue types + accessing missing types")
    print("="*60)
    
    data = create_sample_data()
    data_dict = {
        "features": data["features"].tolist(),
        "label": [data["label_names"][l] for l in data["labels"]],
    }
    
    lab = Datalab(data=Dataset.from_dict(data_dict), label_name="label")
    
    # Only run label issues
    lab.find_issues(
        pred_probs=data["pred_probs"],
        features=data["features"],
        issue_types={"label": {}}
    )
    
    summary = lab.get_issue_summary()
    health_score = lab.info["statistics"]["health_score"]
    
    print(f"Computed issue_types: {summary['issue_type'].tolist()}")
    print(f"health_score: {health_score}")
    print(f"Expected health_score (mean of scores): {summary['score'].mean()}")
    
    # Try to access non-computed issue type
    try:
        lab.get_issues("outlier")
        print("[ERROR] get_issues('outlier') should have raised ValueError!")
        outlier_error_msg = None
    except ValueError as e:
        outlier_error_msg = str(e)
        print(f"get_issues('outlier') raised: {outlier_error_msg[:100]}...")
    
    try:
        lab.get_info("outlier")
        print("[ERROR] get_info('outlier') should have raised ValueError!")
        info_error_msg = None
    except ValueError as e:
        info_error_msg = str(e)
        print(f"get_info('outlier') raised: {info_error_msg[:100]}...")
    
    try:
        lab.get_issue_summary("outlier")
        print("[ERROR] get_issue_summary('outlier') should have raised ValueError!")
        summary_error_msg = None
    except ValueError as e:
        summary_error_msg = str(e)
        print(f"get_issue_summary('outlier') raised: {summary_error_msg}")
    
    # Now run additional issue types and check health_score update
    lab.find_issues(
        features=data["features"],
        knn_graph=data["knn_graph"],
        issue_types={"near_duplicate": {}}
    )
    
    new_summary = lab.get_issue_summary()
    new_health_score = lab.info["statistics"]["health_score"]
    expected_health_score = new_summary["score"].mean()
    
    print(f"\nAfter adding near_duplicate:")
    print(f"  issue_types: {new_summary['issue_type'].tolist()}")
    print(f"  health_score: {new_health_score}")
    print(f"  expected (mean): {expected_health_score}")
    print(f"  match: {np.isclose(new_health_score, expected_health_score)}")
    
    return {
        "get_issues_raises": outlier_error_msg is not None,
        "get_info_raises": info_error_msg is not None,
        "get_issue_summary_raises": summary_error_msg is not None,
        "health_score_matches_mean": np.isclose(new_health_score, expected_health_score),
    }


def test_3_label_class_name_conversion():
    """Test 3: Label class name conversion in get_issues and get_info."""
    print("\n" + "="*60)
    print("Test 3: Label class name conversion")
    print("="*60)
    
    data = create_sample_data()
    data_dict = {
        "features": data["features"].tolist(),
        "label": [data["label_names"][l] for l in data["labels"]],
    }
    
    lab = Datalab(data=Dataset.from_dict(data_dict), label_name="label")
    
    lab.find_issues(
        pred_probs=data["pred_probs"],
        features=data["features"],
        issue_types={"label": {}}
    )
    
    # Check get_issues for label
    issues = lab.get_issues("label")
    print(f"Columns in get_issues('label'): {issues.columns.tolist()}")
    
    has_given_label = "given_label" in issues.columns
    has_predicted_label = "predicted_label" in issues.columns
    print(f"Has given_label column: {has_given_label}")
    print(f"Has predicted_label column: {has_predicted_label}")
    
    if has_given_label:
        sample_given = issues["given_label"].head(5).tolist()
        print(f"Sample given_label values: {sample_given}")
        # Check if they are string class names, not integers
        are_strings = all(isinstance(x, str) or (isinstance(x, np.ndarray) and x.dtype.kind in {'U', 'S', 'O'})
                         for x in sample_given)
        print(f"given_label values are strings/class_names: {are_strings}")
    
    # Check get_info
    info = lab.get_info("label")
    info_keys = [k for k in info.keys() if not k.startswith("_")]
    print(f"\nget_info('label') keys: {info_keys[:10]}")
    
    if "given_label" in info:
        sample_info_given = info["given_label"][:5]
        print(f"Sample info given_label: {sample_info_given}")
    
    return {
        "has_given_label_col": has_given_label,
        "has_predicted_label_col": has_predicted_label,
    }


def test_4_near_duplicate_extra_columns():
    """Test 4: near_duplicate extra columns in get_issues."""
    print("\n" + "="*60)
    print("Test 4: near_duplicate extra columns")
    print("="*60)
    
    data = create_sample_data()
    data_dict = {
        "features": data["features"].tolist(),
        "label": [data["label_names"][l] for l in data["labels"]],
    }
    
    lab = Datalab(data=Dataset.from_dict(data_dict), label_name="label")
    
    lab.find_issues(
        features=data["features"],
        knn_graph=data["knn_graph"],
        issue_types={"near_duplicate": {}}
    )
    
    issues = lab.get_issues("near_duplicate")
    print(f"Columns in get_issues('near_duplicate'): {issues.columns.tolist()}")
    
    expected_extra = ["near_duplicate_sets", "distance_to_nearest_neighbor"]
    found_extra = [c for c in issues.columns if c in expected_extra]
    print(f"Expected extra cols: {expected_extra}")
    print(f"Found extra cols: {found_extra}")
    
    # Check info
    info = lab.get_info("near_duplicate")
    info_keys = [k for k in info.keys() if not k.startswith("_")]
    print(f"\ninfo keys: {info_keys}")
    
    return {
        "extra_columns_found": found_extra,
        "expected_extra_columns": expected_extra,
    }


def test_5_data_valuation_score_range():
    """Test 5: data_valuation score should be in [0, 1] range."""
    print("\n" + "="*60)
    print("Test 5: data_valuation score range")
    print("="*60)
    
    data = create_sample_data()
    data_dict = {
        "features": data["features"].tolist(),
        "label": [data["label_names"][l] for l in data["labels"]],
    }
    
    lab = Datalab(data=Dataset.from_dict(data_dict), label_name="label")
    
    lab.find_issues(
        features=data["features"],
        knn_graph=data["knn_graph"],
        issue_types={"data_valuation": {}}
    )
    
    issues = lab.get_issues("data_valuation")
    scores = issues["data_valuation_score"]
    
    print(f"data_valuation_score - min: {scores.min()}")
    print(f"data_valuation_score - max: {scores.max()}")
    print(f"data_valuation_score - mean: {scores.mean()}")
    
    in_range = (scores >= 0).all() and (scores <= 1).all()
    print(f"All scores in [0, 1]: {in_range}")
    
    # Check summary score
    summary = lab.get_issue_summary("data_valuation")
    summary_score = summary["score"].iloc[0]
    print(f"\nissue_summary score: {summary_score}")
    print(f"summary score in [0, 1]: {0 <= summary_score <= 1}")
    
    return {
        "all_scores_in_range": bool(in_range),
        "min_score": float(scores.min()),
        "max_score": float(scores.max()),
        "summary_score": float(summary_score),
    }


class CustomTestIssueManager(IssueManager):
    """Custom issue manager for testing save/load."""
    issue_name = "custom_test"
    description = "A custom test issue manager."
    
    def find_issues(self, custom_threshold: float = 0.5, **_) -> None:
        N = len(self.datalab.data)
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


def test_6_custom_issue_manager_save_load():
    """Test 6: Custom IssueManager save/load consistency."""
    print("\n" + "="*60)
    print("Test 6: Custom IssueManager save/load consistency")
    print("="*60)
    
    # Register custom issue manager
    register(CustomTestIssueManager, task="classification")
    
    data = create_sample_data()
    data_dict = {
        "features": data["features"].tolist(),
        "label": [data["label_names"][l] for l in data["labels"]],
    }
    
    lab = Datalab(data=Dataset.from_dict(data_dict), label_name="label")
    
    # Run custom issue manager
    lab.find_issues(
        features=data["features"],
        issue_types={"custom_test": {"custom_threshold": 0.3}}
    )
    
    # Save original state
    original_issues = lab.get_issues().copy()
    original_summary = lab.get_issue_summary().copy()
    original_info = lab.get_info("custom_test").copy()
    original_health_score = lab.info["statistics"]["health_score"]
    
    print(f"Original issue types: {original_summary['issue_type'].tolist()}")
    print(f"Original custom_test info keys: {list(original_info.keys())}")
    
    # Save to disk
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "saved_lab")
        lab.save(save_path, force=True)
        
        # Load back
        # We need to provide the data again since it's not saved
        loaded_lab = Datalab.load(save_path, data=Dataset.from_dict(data_dict))
        
        # Check loaded state
        loaded_issues = loaded_lab.get_issues()
        loaded_summary = loaded_lab.get_issue_summary()
        
        print(f"\nLoaded issue types: {loaded_summary['issue_type'].tolist()}")
        
        try:
            loaded_info = loaded_lab.get_info("custom_test")
            print(f"Loaded custom_test info keys: {list(loaded_info.keys())}")
            info_loadable = True
        except Exception as e:
            print(f"Error loading custom_test info: {e}")
            info_loadable = False
        
        # Check if loaded issues match original
        issues_match = set(original_issues.columns) == set(loaded_issues.columns)
        print(f"\nIssues columns match: {issues_match}")
        
        # Check health_score
        loaded_health_score = loaded_lab.info["statistics"].get("health_score")
        print(f"Original health_score: {original_health_score}")
        print(f"Loaded health_score: {loaded_health_score}")
    
    return {
        "info_loadable": info_loadable,
        "issues_columns_match": issues_match,
    }


def run_all_tests():
    """Run all regression tests."""
    print("\n" + "#"*60)
    print("DATALAB REGRESSION TEST SUITE")
    print("#"*60)
    
    results = {}
    
    # Test 1: Duplicate runs
    results["test_1_duplicate_runs"] = test_1_duplicate_runs()
    
    # Test 2: Partial issue types
    results["test_2_partial_issue_types"] = test_2_partial_issue_types()
    
    # Test 3: Label class name conversion
    results["test_3_label_class_name_conversion"] = test_3_label_class_name_conversion()
    
    # Test 4: near_duplicate extra columns
    results["test_4_near_duplicate_extra_columns"] = test_4_near_duplicate_extra_columns()
    
    # Test 5: data_valuation score range
    results["test_5_data_valuation_score_range"] = test_5_data_valuation_score_range()
    
    # Test 6: Custom IssueManager save/load
    results["test_6_custom_issue_manager_save_load"] = test_6_custom_issue_manager_save_load()
    
    # Print summary
    print("\n" + "#"*60)
    print("TEST SUMMARY")
    print("#"*60)
    
    for test_name, result in results.items():
        print(f"\n{test_name}:")
        for key, value in result.items():
            print(f"  {key}: {value}")
    
    return results


if __name__ == "__main__":
    run_all_tests()
