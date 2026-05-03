from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import NearestNeighbors

from cleanlab.datalab.datalab import Datalab
from cleanlab.datalab.internal.recommendations import (
    AllRecommendations,
    IssueRecommendations,
    LabelRecommendationGenerator,
    OutlierRecommendationGenerator,
    NearDuplicateRecommendationGenerator,
    DataValuationRecommendationGenerator,
    RecommendationType,
    RecommendationPriority,
    SampleRecommendation,
)


class TestSampleRecommendation:
    def test_to_dict(self):
        rec = SampleRecommendation(
            example_index=0,
            issue_type="label",
            recommendation_type=RecommendationType.LABEL_CORRECTION,
            priority=RecommendationPriority.HIGH,
            confidence=0.9,
            details={"given_label": 0, "predicted_label": 1},
            suggested_action="Review label"
        )
        rec_dict = rec.to_dict()

        assert rec_dict["example_index"] == 0
        assert rec_dict["issue_type"] == "label"
        assert rec_dict["recommendation_type"] == "label_correction"
        assert rec_dict["priority"] == "high"
        assert rec_dict["confidence"] == 0.9
        assert rec_dict["details"] == {"given_label": 0, "predicted_label": 1}
        assert rec_dict["suggested_action"] == "Review label"


class TestIssueRecommendations:
    def test_to_dataframe_empty(self):
        recs = IssueRecommendations(issue_type="label")
        df = recs.to_dataframe()

        assert isinstance(df, pd.DataFrame)
        assert df.empty
        assert list(df.columns) == [
            "example_index", "issue_type", "recommendation_type",
            "priority", "confidence", "suggested_action"
        ]

    def test_to_dataframe_empty_no_ensure_columns(self):
        recs = IssueRecommendations(issue_type="label")
        df = recs.to_dataframe(ensure_columns=False)

        assert isinstance(df, pd.DataFrame)
        assert df.empty

    def test_to_dataframe_with_recommendations(self):
        rec1 = SampleRecommendation(
            example_index=0,
            issue_type="label",
            recommendation_type=RecommendationType.LABEL_CORRECTION,
            priority=RecommendationPriority.HIGH,
            confidence=0.9,
            details={"given_label": 0, "predicted_label": 1},
            suggested_action="Review label"
        )
        rec2 = SampleRecommendation(
            example_index=1,
            issue_type="label",
            recommendation_type=RecommendationType.LABEL_CORRECTION,
            priority=RecommendationPriority.MEDIUM,
            confidence=0.7,
            details={"given_label": 1, "predicted_label": 0},
            suggested_action="Review label"
        )

        recs = IssueRecommendations(
            issue_type="label",
            recommendations=[rec1, rec2],
            summary={"total": 2}
        )

        df = recs.to_dataframe()

        assert len(df) == 2
        assert "example_index" in df.columns
        assert "issue_type" in df.columns
        assert "recommendation_type" in df.columns
        assert "priority" in df.columns
        assert "confidence" in df.columns
        assert "suggested_action" in df.columns
        assert "given_label" in df.columns
        assert "predicted_label" in df.columns

    def test_get_by_priority(self):
        rec1 = SampleRecommendation(
            example_index=0,
            issue_type="label",
            recommendation_type=RecommendationType.LABEL_CORRECTION,
            priority=RecommendationPriority.HIGH,
            confidence=0.9,
            details={},
            suggested_action=""
        )
        rec2 = SampleRecommendation(
            example_index=1,
            issue_type="label",
            recommendation_type=RecommendationType.LABEL_CORRECTION,
            priority=RecommendationPriority.MEDIUM,
            confidence=0.7,
            details={},
            suggested_action=""
        )

        recs = IssueRecommendations(
            issue_type="label",
            recommendations=[rec1, rec2]
        )

        high_priority = recs.get_by_priority(RecommendationPriority.HIGH)
        assert len(high_priority) == 1
        assert high_priority[0].example_index == 0

        medium_priority = recs.get_by_priority(RecommendationPriority.MEDIUM)
        assert len(medium_priority) == 1
        assert medium_priority[0].example_index == 1

    def test_get_high_priority(self):
        rec1 = SampleRecommendation(
            example_index=0,
            issue_type="label",
            recommendation_type=RecommendationType.LABEL_CORRECTION,
            priority=RecommendationPriority.HIGH,
            confidence=0.9,
            details={},
            suggested_action=""
        )
        rec2 = SampleRecommendation(
            example_index=1,
            issue_type="label",
            recommendation_type=RecommendationType.LABEL_CORRECTION,
            priority=RecommendationPriority.LOW,
            confidence=0.5,
            details={},
            suggested_action=""
        )

        recs = IssueRecommendations(
            issue_type="label",
            recommendations=[rec1, rec2]
        )

        high_priority = recs.get_high_priority()
        assert len(high_priority) == 1
        assert high_priority[0].priority == RecommendationPriority.HIGH


class TestAllRecommendations:
    def test_get_all(self):
        label_recs = IssueRecommendations(
            issue_type="label",
            recommendations=[
                SampleRecommendation(
                    example_index=0,
                    issue_type="label",
                    recommendation_type=RecommendationType.LABEL_CORRECTION,
                    priority=RecommendationPriority.HIGH,
                    confidence=0.9,
                    details={},
                    suggested_action=""
                )
            ]
        )
        outlier_recs = IssueRecommendations(issue_type="outlier")

        all_recs = AllRecommendations({
            "label": label_recs,
            "outlier": outlier_recs
        })

        result = all_recs.get()
        assert "label" in result
        assert "outlier" in result

        label_result = all_recs.get("label")
        assert label_result.issue_type == "label"
        assert len(label_result.recommendations) == 1

    def test_to_dataframe_all(self):
        label_recs = IssueRecommendations(
            issue_type="label",
            recommendations=[
                SampleRecommendation(
                    example_index=0,
                    issue_type="label",
                    recommendation_type=RecommendationType.LABEL_CORRECTION,
                    priority=RecommendationPriority.HIGH,
                    confidence=0.9,
                    details={},
                    suggested_action=""
                )
            ]
        )
        outlier_recs = IssueRecommendations(
            issue_type="outlier",
            recommendations=[
                SampleRecommendation(
                    example_index=1,
                    issue_type="outlier",
                    recommendation_type=RecommendationType.REMOVE_SAMPLE,
                    priority=RecommendationPriority.MEDIUM,
                    confidence=0.7,
                    details={},
                    suggested_action=""
                )
            ]
        )

        all_recs = AllRecommendations({
            "label": label_recs,
            "outlier": outlier_recs
        })

        df = all_recs.to_dataframe()
        assert len(df) == 2

        label_df = all_recs.to_dataframe("label")
        assert len(label_df) == 1
        assert label_df.iloc[0]["issue_type"] == "label"

    def test_to_dataframe_empty(self):
        all_recs = AllRecommendations({
            "label": IssueRecommendations(issue_type="label"),
            "outlier": IssueRecommendations(issue_type="outlier")
        })

        df = all_recs.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert df.empty
        assert list(df.columns) == [
            "example_index", "issue_type", "recommendation_type",
            "priority", "confidence", "suggested_action"
        ]

    def test_to_dataframe_specific_type_empty(self):
        all_recs = AllRecommendations({
            "label": IssueRecommendations(issue_type="label"),
            "outlier": IssueRecommendations(issue_type="outlier")
        })

        label_df = all_recs.to_dataframe("label")
        assert isinstance(label_df, pd.DataFrame)
        assert label_df.empty
        assert list(label_df.columns) == [
            "example_index", "issue_type", "recommendation_type",
            "priority", "confidence", "suggested_action"
        ]

    def test_summary(self):
        label_recs = IssueRecommendations(
            issue_type="label",
            recommendations=[],
            summary={"total_label_issues": 5}
        )
        outlier_recs = IssueRecommendations(
            issue_type="outlier",
            recommendations=[],
            summary={"total_outlier_issues": 3}
        )

        all_recs = AllRecommendations({
            "label": label_recs,
            "outlier": outlier_recs
        })

        summary = all_recs.summary
        assert "label" in summary
        assert "outlier" in summary
        assert summary["label"]["total_label_issues"] == 5
        assert summary["outlier"]["total_outlier_issues"] == 3

    def test_get_high_priority(self):
        label_recs = IssueRecommendations(
            issue_type="label",
            recommendations=[
                SampleRecommendation(
                    example_index=0,
                    issue_type="label",
                    recommendation_type=RecommendationType.LABEL_CORRECTION,
                    priority=RecommendationPriority.HIGH,
                    confidence=0.9,
                    details={},
                    suggested_action=""
                ),
                SampleRecommendation(
                    example_index=1,
                    issue_type="label",
                    recommendation_type=RecommendationType.LABEL_CORRECTION,
                    priority=RecommendationPriority.LOW,
                    confidence=0.5,
                    details={},
                    suggested_action=""
                )
            ]
        )
        outlier_recs = IssueRecommendations(
            issue_type="outlier",
            recommendations=[
                SampleRecommendation(
                    example_index=2,
                    issue_type="outlier",
                    recommendation_type=RecommendationType.REMOVE_SAMPLE,
                    priority=RecommendationPriority.HIGH,
                    confidence=0.95,
                    details={},
                    suggested_action=""
                )
            ]
        )

        all_recs = AllRecommendations({
            "label": label_recs,
            "outlier": outlier_recs
        })

        high_priority = all_recs.get_high_priority()
        assert len(high_priority) == 2
        assert high_priority[0].confidence >= high_priority[1].confidence


class TestRecommendationGeneratorsEdgeCases:
    @pytest.fixture
    def empty_lab(self):
        np.random.seed(42)
        N = 10
        K = 2

        X = np.random.rand(N, 2)
        labels = np.random.randint(0, K, size=N)

        lab = Datalab(data={"X": X.tolist(), "label": labels}, label_name="label")
        return lab

    def test_label_generator_no_issues(self, empty_lab):
        generator = LabelRecommendationGenerator(empty_lab)
        recs = generator.generate()

        assert recs.issue_type == "label"
        assert len(recs.recommendations) == 0
        assert recs.summary["total_label_issues"] == 0
        assert recs.summary["high_priority"] == 0
        assert recs.summary["medium_priority"] == 0
        assert recs.summary["low_priority"] == 0

    def test_outlier_generator_no_issues(self, empty_lab):
        generator = OutlierRecommendationGenerator(empty_lab)
        recs = generator.generate()

        assert recs.issue_type == "outlier"
        assert len(recs.recommendations) == 0
        assert recs.summary["total_outlier_issues"] == 0

    def test_near_duplicate_generator_no_issues(self, empty_lab):
        generator = NearDuplicateRecommendationGenerator(empty_lab)
        recs = generator.generate()

        assert recs.issue_type == "near_duplicate"
        assert len(recs.recommendations) == 0
        assert recs.summary["total_near_duplicate_sets"] == 0

    def test_data_valuation_generator_no_issues(self, empty_lab):
        generator = DataValuationRecommendationGenerator(empty_lab)
        recs = generator.generate()

        assert recs.issue_type == "data_valuation"
        assert len(recs.recommendations) == 0
        assert recs.summary["total_low_value_examples"] == 0


class TestRecommendationGenerators:
    @pytest.fixture
    def lab_with_issues(self):
        np.random.seed(42)
        N = 50
        K = 3

        X = np.vstack([
            np.random.normal(-1, 0.3, (15, 2)),
            np.random.normal(0, 0.3, (20, 2)),
            np.random.normal(1, 0.3, (15, 2)),
        ])

        labels = np.array([0]*15 + [1]*20 + [2]*15)

        labels[0] = 2
        labels[1] = 2
        labels[49] = 0

        pred_probs = np.zeros((N, K))
        for i in range(N):
            if i < 15:
                pred_probs[i] = [0.8, 0.15, 0.05]
            elif i < 35:
                pred_probs[i] = [0.1, 0.8, 0.1]
            else:
                pred_probs[i] = [0.05, 0.15, 0.8]

        pred_probs[0] = [0.1, 0.1, 0.8]
        pred_probs[1] = [0.15, 0.05, 0.8]
        pred_probs[49] = [0.85, 0.1, 0.05]

        lab = Datalab(data={"X": X.tolist(), "label": labels}, label_name="label")

        knn = NearestNeighbors(n_neighbors=10, metric="euclidean").fit(X)
        knn_graph = knn.kneighbors_graph(mode="distance")

        lab.find_issues(
            pred_probs=pred_probs,
            features=X,
            knn_graph=knn_graph
        )

        return lab

    def test_label_recommendation_generator(self, lab_with_issues):
        generator = LabelRecommendationGenerator(lab_with_issues)
        recs = generator.generate()

        assert recs.issue_type == "label"
        assert isinstance(recs, IssueRecommendations)

        if recs.recommendations:
            for rec in recs.recommendations:
                assert rec.issue_type == "label"
                assert rec.recommendation_type == RecommendationType.LABEL_CORRECTION
                assert isinstance(rec.priority, RecommendationPriority)
                assert 0 <= rec.confidence <= 1

    def test_outlier_recommendation_generator(self, lab_with_issues):
        generator = OutlierRecommendationGenerator(lab_with_issues)
        recs = generator.generate()

        assert recs.issue_type == "outlier"
        assert isinstance(recs, IssueRecommendations)

        if recs.recommendations:
            for rec in recs.recommendations:
                assert rec.issue_type == "outlier"
                assert rec.recommendation_type == RecommendationType.REMOVE_SAMPLE
                assert isinstance(rec.priority, RecommendationPriority)
                assert 0 <= rec.confidence <= 1

    def test_near_duplicate_recommendation_generator(self, lab_with_issues):
        generator = NearDuplicateRecommendationGenerator(lab_with_issues)
        recs = generator.generate()

        assert recs.issue_type == "near_duplicate"
        assert isinstance(recs, IssueRecommendations)

        if recs.recommendations:
            for rec in recs.recommendations:
                assert rec.issue_type == "near_duplicate"
                assert rec.recommendation_type == RecommendationType.MERGE_DUPLICATES
                assert isinstance(rec.priority, RecommendationPriority)
                assert 0 <= rec.confidence <= 1


class TestDatalabRecommendations:
    @pytest.fixture
    def simple_lab(self):
        np.random.seed(42)
        N = 30
        K = 2

        X = np.random.rand(N, 2)
        labels = np.random.randint(0, K, size=N)
        pred_probs = np.random.rand(N, K)
        pred_probs /= pred_probs.sum(axis=1, keepdims=True)

        lab = Datalab(data={"X": X.tolist(), "label": labels}, label_name="label")

        knn = NearestNeighbors(n_neighbors=5, metric="euclidean").fit(X)
        knn_graph = knn.kneighbors_graph(mode="distance")

        lab.find_issues(
            pred_probs=pred_probs,
            features=X,
            knn_graph=knn_graph
        )

        return lab

    def test_get_recommendations_all(self, simple_lab):
        recs = simple_lab.get_recommendations()

        assert isinstance(recs, AllRecommendations)

        df = recs.to_dataframe()
        assert isinstance(df, pd.DataFrame)

        summary = recs.summary
        assert isinstance(summary, dict)

        assert "label" in summary
        assert "outlier" in summary
        assert "near_duplicate" in summary
        assert "data_valuation" in summary

    def test_get_recommendations_specific_type(self, simple_lab):
        label_recs = simple_lab.get_recommendations("label")

        assert isinstance(label_recs, AllRecommendations)

        df = label_recs.to_dataframe()
        assert isinstance(df, pd.DataFrame)

    def test_get_recommendations_invalid_type(self, simple_lab):
        with pytest.raises(ValueError, match="Invalid issue_type"):
            simple_lab.get_recommendations("invalid_type")

    def test_get_recommendations_no_issues(self):
        np.random.seed(42)
        N = 10
        K = 2

        X = np.random.rand(N, 2)
        labels = np.random.randint(0, K, size=N)
        pred_probs = np.random.rand(N, K)
        pred_probs /= pred_probs.sum(axis=1, keepdims=True)

        lab = Datalab(data={"X": X.tolist(), "label": labels}, label_name="label")

        recs = lab.get_recommendations()

        assert isinstance(recs, AllRecommendations)

        df = recs.to_dataframe()
        assert isinstance(df, pd.DataFrame)

        summary = recs.summary
        assert isinstance(summary, dict)

        for issue_type in ["label", "outlier", "near_duplicate", "data_valuation"]:
            assert issue_type in summary

    def test_dataframe_column_stability(self, simple_lab):
        recs = simple_lab.get_recommendations()

        df = recs.to_dataframe()

        base_columns = ["example_index", "issue_type", "recommendation_type", "priority", "confidence", "suggested_action"]

        for col in base_columns:
            assert col in df.columns, f"Missing column: {col}"

    def test_dataframe_column_stability_empty(self):
        np.random.seed(42)
        N = 10
        K = 2

        X = np.random.rand(N, 2)
        labels = np.random.randint(0, K, size=N)

        lab = Datalab(data={"X": X.tolist(), "label": labels}, label_name="label")

        recs = lab.get_recommendations()

        df = recs.to_dataframe()

        base_columns = ["example_index", "issue_type", "recommendation_type", "priority", "confidence", "suggested_action"]

        assert df.empty

        for col in base_columns:
            assert col in df.columns, f"Missing column in empty DataFrame: {col}"


class TestPublicAPI:
    def test_recommendations_module_import(self):
        import cleanlab

        assert hasattr(cleanlab, 'recommendations')

        recs_module = cleanlab.recommendations

        assert hasattr(recs_module, 'AllRecommendations')
        assert hasattr(recs_module, 'IssueRecommendations')
        assert hasattr(recs_module, 'SampleRecommendation')
        assert hasattr(recs_module, 'RecommendationType')
        assert hasattr(recs_module, 'RecommendationPriority')

    def test_recommendation_type_enum(self):
        import cleanlab

        RecommendationType = cleanlab.recommendations.RecommendationType

        assert RecommendationType.LABEL_CORRECTION.value == "label_correction"
        assert RecommendationType.REMOVE_SAMPLE.value == "remove_sample"
        assert RecommendationType.DOWNWEIGHT_SAMPLE.value == "downweight_sample"
        assert RecommendationType.MERGE_DUPLICATES.value == "merge_duplicates"
        assert RecommendationType.REVIEW_PRIORITY.value == "review_priority"

    def test_recommendation_priority_enum(self):
        import cleanlab

        RecommendationPriority = cleanlab.recommendations.RecommendationPriority

        assert RecommendationPriority.HIGH.value == "high"
        assert RecommendationPriority.MEDIUM.value == "medium"
        assert RecommendationPriority.LOW.value == "low"


class TestUsageExample:
    def test_complete_workflow(self):
        import cleanlab
        import numpy as np
        from sklearn.neighbors import NearestNeighbors
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split

        np.random.seed(42)
        N = 100
        K = 3

        X = np.vstack([
            np.random.normal(-1, 0.3, (30, 2)),
            np.random.normal(0, 0.3, (40, 2)),
            np.random.normal(1, 0.3, (30, 2)),
        ])

        y = np.array([0]*30 + [1]*40 + [2]*30)

        y[0] = 2
        y[1] = 2

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        clf = LogisticRegression(random_state=42)
        clf.fit(X_train, y_train)

        pred_probs = clf.predict_proba(X)

        lab = cleanlab.Datalab(data={"X": X.tolist(), "label": y}, label_name="label")

        knn = NearestNeighbors(n_neighbors=10, metric="euclidean").fit(X)
        knn_graph = knn.kneighbors_graph(mode="distance")

        lab.find_issues(
            pred_probs=pred_probs,
            features=X,
            knn_graph=knn_graph
        )

        all_recommendations = lab.get_recommendations()

        assert isinstance(all_recommendations, cleanlab.recommendations.AllRecommendations)

        summary = all_recommendations.summary
        assert isinstance(summary, dict)

        recommendations_df = all_recommendations.to_dataframe()
        assert isinstance(recommendations_df, pd.DataFrame)

        high_priority = all_recommendations.get_high_priority()
        assert isinstance(high_priority, list)

        label_recommendations = lab.get_recommendations("label")
        assert isinstance(label_recommendations, cleanlab.recommendations.AllRecommendations)

        if not recommendations_df.empty:
            assert "example_index" in recommendations_df.columns
            assert "issue_type" in recommendations_df.columns
            assert "recommendation_type" in recommendations_df.columns
            assert "priority" in recommendations_df.columns
            assert "confidence" in recommendations_df.columns
            assert "suggested_action" in recommendations_df.columns
