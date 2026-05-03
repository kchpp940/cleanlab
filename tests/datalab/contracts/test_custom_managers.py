"""
Contract tests for custom IssueManager registration and compatibility.

This module verifies that:
1. Custom IssueManagers can be registered and used correctly
2. Old/custom IssueManagers are not affected by internal extensions
3. The registration mechanism remains backward-compatible
4. The base IssueManager API contract is stable

Key contracts verified:
- Custom IssueManagers must define `issue_name` class variable
- Custom IssueManagers must implement `find_issues` method
- `register` decorator works correctly
- Registered IssueManagers can be used in Datalab.find_issues()
- Old IssueManagers work with new internal extension points
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from cleanlab.datalab.internal.issue_manager import IssueManager
from cleanlab.datalab.internal.issue_manager_factory import REGISTRY, register
from cleanlab.datalab.internal.task import Task


class TestCustomIssueManagerRegistration:
    """
    Contract tests for custom IssueManager registration.
    """

    @pytest.fixture
    def registry_backup(self):
        """Backup and restore REGISTRY to avoid affecting other tests."""
        original_registry = copy.deepcopy(REGISTRY)
        yield original_registry
        REGISTRY.clear()
        REGISTRY.update(original_registry)

    def test_custom_issue_manager_requires_issue_name(self):
        """
        Test that IssueManager subclass requires issue_name class variable.

        Contract:
        - Any subclass of IssueManager that doesn't define `issue_name`
          should raise an error at class definition time (either TypeError
          from metaclass or NotImplementedError from __init_subclass__)
        """
        with pytest.raises((TypeError, NotImplementedError)) as exc_info:
            class InvalidIssueManager(IssueManager):
                def find_issues(self, **kwargs):
                    pass

        assert "issue_name" in str(exc_info.value).lower()

    def test_custom_issue_manager_with_issue_name(self, registry_backup):
        """
        Test that IssueManager subclass with issue_name works correctly.

        Contract:
        - IssueManager subclass with `issue_name` class variable should be valid
        - Metaclass should automatically add `issue_score_key`
        """
        class ValidIssueManager(IssueManager):
            issue_name = "test_issue"

            def find_issues(self, **kwargs):
                pass

        assert ValidIssueManager.issue_name == "test_issue"
        assert ValidIssueManager.issue_score_key == "test_issue_score"

    def test_register_decorator(self, registry_backup):
        """
        Test that @register decorator correctly registers IssueManager.

        Contract:
        - @register decorator should add IssueManager to REGISTRY
        - Default task is classification
        """
        assert "custom_decorated" not in REGISTRY.get(Task.CLASSIFICATION, {})

        @register
        class DecoratedIssueManager(IssueManager):
            issue_name = "custom_decorated"

            def find_issues(self, **kwargs):
                pass

        assert "custom_decorated" in REGISTRY[Task.CLASSIFICATION]
        assert REGISTRY[Task.CLASSIFICATION]["custom_decorated"] == DecoratedIssueManager

    def test_register_function_call(self, registry_backup):
        """
        Test that register() function call correctly registers IssueManager.

        Contract:
        - register(cls, task="...") should add IssueManager to specified task
        """
        assert "custom_function" not in REGISTRY.get(Task.REGRESSION, {})

        class FunctionRegisteredIssueManager(IssueManager):
            issue_name = "custom_function"

            def find_issues(self, **kwargs):
                pass

        register(FunctionRegisteredIssueManager, task="regression")

        assert "custom_function" in REGISTRY[Task.REGRESSION]
        assert REGISTRY[Task.REGRESSION]["custom_function"] == FunctionRegisteredIssueManager

    def test_register_overwrite_warning(self, registry_backup, capsys):
        """
        Test that re-registering same issue_name prints warning.

        Contract:
        - Re-registering an existing issue_name should print a warning
        - But should still overwrite the registration
        """
        @register
        class OriginalIssueManager(IssueManager):
            issue_name = "overwrite_test"

            def find_issues(self, **kwargs):
                pass

        assert REGISTRY[Task.CLASSIFICATION]["overwrite_test"] == OriginalIssueManager

        @register
        class NewIssueManager(IssueManager):
            issue_name = "overwrite_test"

            def find_issues(self, **kwargs):
                pass

        captured = capsys.readouterr()
        assert "Warning" in captured.out
        assert "overwrite_test" in captured.out
        assert "NewIssueManager" in captured.out

        assert REGISTRY[Task.CLASSIFICATION]["overwrite_test"] == NewIssueManager

    def test_register_non_issue_manager_subclass_raises(self, registry_backup):
        """
        Test that registering non-IssueManager subclass raises ValueError.

        Contract:
        - register() should raise ValueError if class is not subclass of IssueManager
        """
        class NotAnIssueManager:
            issue_name = "not_valid"

            def find_issues(self, **kwargs):
                pass

        with pytest.raises(ValueError) as exc_info:
            register(NotAnIssueManager)

        assert "subclass of IssueManager" in str(exc_info.value)

    def test_register_invalid_task_raises(self, registry_backup):
        """
        Test that registering with invalid task raises ValueError.

        Contract:
        - register() with invalid task should raise ValueError
        """
        class ValidIssueManager(IssueManager):
            issue_name = "valid_issue"

            def find_issues(self, **kwargs):
                pass

        with pytest.raises(ValueError) as exc_info:
            register(ValidIssueManager, task="invalid_task")

        assert "task" in str(exc_info.value).lower()


class TestCustomIssueManagerUsage:
    """
    Contract tests for using custom IssueManagers with Datalab.
    """

    @pytest.fixture
    def registry_backup(self):
        """Backup and restore REGISTRY."""
        original_registry = copy.deepcopy(REGISTRY)
        yield original_registry
        REGISTRY.clear()
        REGISTRY.update(original_registry)

    def test_custom_issue_manager_make_summary(self, custom_issue_manager_class):
        """
        Test that custom IssueManager can use make_summary.

        Contract:
        - make_summary(score) should return DataFrame with issue_type and score
        - score must be between 0 and 1
        """
        CustomManager = custom_issue_manager_class

        for valid_score in [0.0, 0.5, 1.0]:
            summary = CustomManager.make_summary(score=valid_score)
            assert isinstance(summary, pd.DataFrame)
            assert "issue_type" in summary.columns
            assert "score" in summary.columns
            assert summary["issue_type"].iloc[0] == "custom_test"
            assert summary["score"].iloc[0] == valid_score

    def test_custom_issue_manager_make_summary_invalid_score(self, custom_issue_manager_class):
        """
        Test that make_summary with invalid score raises ValueError.

        Contract:
        - make_summary() should raise ValueError if score not in [0, 1]
        """
        CustomManager = custom_issue_manager_class

        for invalid_score in [-0.1, 1.1, float('inf'), float('-inf')]:
            with pytest.raises(ValueError):
                CustomManager.make_summary(score=invalid_score)

    def test_custom_issue_manager_integration(self, simple_lab, sample_data, registry_backup):
        """
        Test that custom IssueManager can be integrated with Datalab.

        Contract:
        - Custom IssueManager should work when registered and used
        - Should produce issues, summary, info in expected formats
        """
        from cleanlab.datalab.internal.issue_manager_factory import _IssueManagerFactory

        @register
        class IntegrationTestManager(IssueManager):
            issue_name = "integration_test"
            description = "Test custom issue manager"

            def find_issues(self, test_param: str = "default", **_) -> None:
                N = len(self.datalab.data)
                scores = np.linspace(0, 1, N)
                is_issue = scores < 0.5

                self.issues = pd.DataFrame(
                    {
                        f"is_{self.issue_name}_issue": is_issue,
                        self.issue_score_key: scores,
                    },
                )
                self.summary = self.make_summary(score=float(scores.mean()))
                self.info = self.collect_info(test_param=test_param)

            def collect_info(self, test_param: str) -> dict:
                return {
                    "test_param": test_param,
                    "num_issues": int(self.issues[f"is_{self.issue_name}_issue"].sum()),
                }

        assert "integration_test" in REGISTRY[Task.CLASSIFICATION]

        manager_class = _IssueManagerFactory.from_str("integration_test", Task.CLASSIFICATION)
        assert manager_class == IntegrationTestManager

        manager = manager_class(datalab=simple_lab)
        manager.find_issues(test_param="custom_value")

        assert isinstance(manager.issues, pd.DataFrame)
        assert "is_integration_test_issue" in manager.issues.columns
        assert "integration_test_score" in manager.issues.columns

        assert isinstance(manager.summary, pd.DataFrame)
        assert "issue_type" in manager.summary.columns
        assert "score" in manager.summary.columns

        assert isinstance(manager.info, dict)
        assert manager.info["test_param"] == "custom_value"

    def test_custom_issue_manager_not_affected_by_internal_extensions(self, registry_backup):
        """
        Test that old/custom IssueManagers work with new internal extension points.

        Contract:
        - IssueManagers following the base API should work even with internal changes
        - Minimal implementation (issue_name + find_issues) should be sufficient
        """
        class MinimalCustomManager(IssueManager):
            issue_name = "minimal_test"

            def find_issues(self, **kwargs) -> None:
                N = len(self.datalab.data)
                scores = np.ones(N)
                self.issues = pd.DataFrame(
                    {
                        f"is_{self.issue_name}_issue": np.zeros(N, dtype=bool),
                        self.issue_score_key: scores,
                    },
                )
                self.summary = self.make_summary(score=1.0)
                self.info = {}

        assert MinimalCustomManager.issue_name == "minimal_test"
        assert MinimalCustomManager.issue_score_key == "minimal_test_score"
        assert hasattr(MinimalCustomManager, "make_summary")
        assert hasattr(MinimalCustomManager, "report")

        manager = MinimalCustomManager(datalab=None)
        assert hasattr(manager, "issues")
        assert hasattr(manager, "summary")
        assert hasattr(manager, "info")

    def test_custom_issue_manager_collect_info_optional(self, registry_backup):
        """
        Test that collect_info is optional for custom IssueManagers.

        Contract:
        - IssueManagers don't have to override collect_info
        - Base implementation raises NotImplementedError
        """
        class ManagerWithoutCollectInfo(IssueManager):
            issue_name = "no_collect_info"

            def find_issues(self, **kwargs) -> None:
                N = len(self.datalab.data) if self.datalab else 10
                scores = np.ones(N)
                self.issues = pd.DataFrame(
                    {
                        f"is_{self.issue_name}_issue": np.zeros(N, dtype=bool),
                        self.issue_score_key: scores,
                    },
                )
                self.summary = self.make_summary(score=1.0)

        manager = ManagerWithoutCollectInfo(datalab=None)

        with pytest.raises(NotImplementedError):
            manager.collect_info()

    def test_custom_issue_manager_with_extra_kwargs(self, simple_lab, sample_data, registry_backup):
        """
        Test that custom IssueManager can accept extra kwargs in find_issues.

        Contract:
        - IssueManager.find_issues should accept **kwargs for flexibility
        - Custom parameters should be passed correctly
        """
        @register
        class KwargsTestManager(IssueManager):
            issue_name = "kwargs_test"

            def find_issues(self, custom_kwarg: int = 42, **kwargs) -> None:
                self._custom_kwarg_value = custom_kwarg
                N = len(self.datalab.data)
                self.issues = pd.DataFrame(
                    {
                        f"is_{self.issue_name}_issue": np.zeros(N, dtype=bool),
                        self.issue_score_key: np.ones(N),
                    },
                )
                self.summary = self.make_summary(score=1.0)
                self.info = {"custom_kwarg": custom_kwarg}

        manager = KwargsTestManager(datalab=simple_lab)
        manager.find_issues(custom_kwarg=99)

        assert manager._custom_kwarg_value == 99
        assert manager.info["custom_kwarg"] == 99

    def test_custom_issue_manager_with_default_kwargs(self, simple_lab, registry_backup):
        """
        Test that custom IssueManager uses default kwargs when not provided.

        Contract:
        - Default parameter values should work correctly
        """
        class DefaultKwargsManager(IssueManager):
            issue_name = "default_kwargs_test"

            def find_issues(self, threshold: float = 0.5, **kwargs) -> None:
                N = len(self.datalab.data) if self.datalab else 10
                self.issues = pd.DataFrame(
                    {
                        f"is_{self.issue_name}_issue": np.zeros(N, dtype=bool),
                        self.issue_score_key: np.ones(N),
                    },
                )
                self.summary = self.make_summary(score=1.0)
                self.info = {"threshold_used": threshold}

        manager = DefaultKwargsManager(datalab=simple_lab)
        manager.find_issues()

        assert manager.info["threshold_used"] == 0.5

        manager2 = DefaultKwargsManager(datalab=simple_lab)
        manager2.find_issues(threshold=0.75)

        assert manager2.info["threshold_used"] == 0.75
