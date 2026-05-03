"""
Consistency/Contract tests for Datalab issue detection results.

HOW TO RUN (RECOMMENDED):
    python -m pytest tests/datalab/contracts/ -v

    This is the only guaranteed stable way. It avoids import errors from
    other test files that may have missing optional dependencies.

PURPOSE:
    This module provides regression tests that ensure the output format of
    Datalab's issue detection remains stable across versions.

    IMPORTANT: These tests DO NOT modify detection algorithms or score meanings.
    They only validate that the output schema (column names, data types, structure)
    remains stable. They are purely observational - they read and validate existing
    outputs without changing any core logic.

COVERAGE:
    - Core IssueManager output format (label, outlier, near_duplicate, data_valuation)
    - DataIssues methods (get_issues, get_info, get_issue_summary)
    - save/load serialization compatibility
    - Custom IssueManager registration
    - health_score calculation consistency

TEST FILES:
    - test_output_contracts.py: Output schema definitions and validation helpers
    - test_issue_managers.py: Core IssueManager output format tests
    - test_data_issues_methods.py: DataIssues public API tests
    - test_serialization.py: save/load round-trip tests
    - test_custom_managers.py: Custom IssueManager registration tests
    - test_contracts_purpose.py: Documentation and proof of read-only behavior
"""
