"""
pytest fixtures and configuration for Datalab contract/consistency tests.

USAGE (RECOMMENDED):
    python -m pytest tests/datalab/contracts/ -v

    This is the recommended way. It only collects and runs tests in this directory,
    avoiding import errors from other test files that may have missing dependencies.

USAGE (ALTERNATIVE, with caveats):
    python -m pytest -m contracts -v

    NOTE: This may fail if other test files in the project have import errors
    (e.g., missing optional dependencies like 'skorch'). Pytest collects ALL
    tests first before applying marker filters, so import errors in unrelated
    test files will cause the run to fail.

PURPOSE:
    These tests verify the output format consistency of Datalab's issue detection.
    They DO NOT modify detection algorithms or score meanings - they only validate
    that the output schema (column names, data types, structure) remains stable.

FIXTURES:
    - sample_data: Reproducible test data with features, labels, knn_graph, pred_probs
    - simple_lab: Basic Datalab instance
    - lab_with_issues: Datalab instance with issues already found
    - custom_issue_manager_class: Example custom IssueManager for testing
    - registry_backup: Backup/restore REGISTRY to prevent side effects

IMPORTANT:
    All fixtures in this file are LOCAL to tests/datalab/contracts/ directory.
    They WILL NOT affect other tests in tests/datalab/ or elsewhere.
    This is enforced by pytest's conftest.py scoping rules.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from datasets import Dataset
from sklearn.neighbors import NearestNeighbors

from cleanlab.datalab.datalab import Datalab
from cleanlab.datalab.internal.issue_manager import IssueManager
from cleanlab.datalab.internal.issue_manager_factory import REGISTRY, register
from cleanlab.datalab.internal.task import Task

SEED = 42


def pytest_collection_modifyitems(config, items):
    """Automatically mark all tests in this directory with 'contracts' marker.
    
    This allows running all contract tests with: python -m pytest -m contracts
    """
    for item in items:
        if "contracts" in str(item.fspath):
            item.add_marker(pytest.mark.contracts)


@pytest.fixture
def sample_data():
    """Create sample data for consistency tests."""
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
        "N": N,
        "K": K,
    }


@pytest.fixture
def simple_lab(sample_data):
    """Create a simple Datalab instance for testing."""
    data_dict = {
        "features": sample_data["features"].tolist(),
        "label": sample_data["labels"],
    }
    return Datalab(data=Dataset.from_dict(data_dict), label_name="label")


@pytest.fixture
def lab_with_issues(simple_lab, sample_data):
    """Create a Datalab instance with issues already found."""
    simple_lab.find_issues(
        pred_probs=sample_data["pred_probs"],
        features=sample_data["features"],
        issue_types={
            "label": {},
            "outlier": {},
            "near_duplicate": {},
            "data_valuation": {},
        },
    )
    return simple_lab


@pytest.fixture
def custom_issue_manager_class():
    """Fixture for a custom IssueManager class."""

    class CustomTestIssueManager(IssueManager):
        issue_name = "custom_test"
        description = "A custom test issue manager for contract testing."
        verbosity_levels = {
            0: [],
            1: [],
            2: ["custom_info"],
        }

        def find_issues(self, custom_threshold: float = 0.5, **_) -> None:
            N = len(self.datalab.data)
            scores = np.random.rand(N)
            is_issue = scores < custom_threshold

            self.issues = pd.DataFrame(
                {
                    f"is_{self.issue_name}_issue": is_issue,
                    self.issue_score_key: scores,
                },
            )
            self.summary = self.make_summary(score=float(scores.mean()))
            self.info = self.collect_info(custom_threshold=custom_threshold)

        def collect_info(self, custom_threshold: float) -> dict:
            return {
                "average_score": float(self.issues[self.issue_score_key].mean()),
                "custom_threshold": custom_threshold,
                "num_issues": int(self.issues[f"is_{self.issue_name}_issue"].sum()),
            }

    return CustomTestIssueManager


@pytest.fixture
def registry_backup():
    """Fixture to backup and restore the REGISTRY."""
    import copy

    original_registry = copy.deepcopy(REGISTRY)
    yield original_registry
    REGISTRY.clear()
    REGISTRY.update(original_registry)
