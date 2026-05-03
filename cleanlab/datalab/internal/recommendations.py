from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from cleanlab.datalab.datalab import Datalab


class RecommendationType(Enum):
    LABEL_CORRECTION = "label_correction"
    REMOVE_SAMPLE = "remove_sample"
    DOWNWEIGHT_SAMPLE = "downweight_sample"
    MERGE_DUPLICATES = "merge_duplicates"
    REVIEW_PRIORITY = "review_priority"


class RecommendationPriority(Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class SampleRecommendation:
    example_index: int
    issue_type: str
    recommendation_type: RecommendationType
    priority: RecommendationPriority
    confidence: float
    details: Dict[str, Any] = field(default_factory=dict)
    suggested_action: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "example_index": self.example_index,
            "issue_type": self.issue_type,
            "recommendation_type": self.recommendation_type.value,
            "priority": self.priority.value,
            "confidence": self.confidence,
            "details": self.details,
            "suggested_action": self.suggested_action,
        }


@dataclass
class IssueRecommendations:
    issue_type: str
    recommendations: List[SampleRecommendation] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)

    def to_dataframe(self, ensure_columns: bool = True) -> pd.DataFrame:
        if not self.recommendations:
            if ensure_columns:
                return pd.DataFrame(columns=[
                    "example_index", "issue_type", "recommendation_type", 
                    "priority", "confidence", "suggested_action"
                ])
            return pd.DataFrame()

        records = [rec.to_dict() for rec in self.recommendations]
        df = pd.DataFrame(records)

        if "details" in df.columns:
            details_df = pd.json_normalize(df["details"])
            df = pd.concat([df.drop(columns=["details"]), details_df], axis=1)

        return df

    def get_by_priority(self, priority: RecommendationPriority) -> List[SampleRecommendation]:
        return [rec for rec in self.recommendations if rec.priority == priority]

    def get_high_priority(self) -> List[SampleRecommendation]:
        return self.get_by_priority(RecommendationPriority.HIGH)

    def get_by_type(self, rec_type: RecommendationType) -> List[SampleRecommendation]:
        return [rec for rec in self.recommendations if rec.recommendation_type == rec_type]


class RecommendationGenerator(ABC):
    def __init__(self, datalab: Datalab):
        self.datalab = datalab

    @abstractmethod
    def generate(self) -> IssueRecommendations:
        pass

    def _calculate_priority(self, score: float, thresholds: Dict[str, float]) -> RecommendationPriority:
        if pd.isna(score):
            return RecommendationPriority.LOW
        if score <= thresholds.get("high", 0.3):
            return RecommendationPriority.HIGH
        elif score <= thresholds.get("medium", 0.6):
            return RecommendationPriority.MEDIUM
        return RecommendationPriority.LOW

    def _calculate_confidence(self, score: float, min_score: float = 0.0, max_score: float = 1.0) -> float:
        if pd.isna(score):
            return 0.5
        normalized = (score - min_score) / (max_score - min_score) if max_score != min_score else 0.5
        normalized = max(0.0, min(1.0, normalized))
        return float(1.0 - normalized)

    def _safe_get_issues(self, issue_type: str) -> pd.DataFrame:
        try:
            return self.datalab.get_issues(issue_type)
        except (ValueError, KeyError):
            return pd.DataFrame()

    def _safe_get_info(self, issue_type: str) -> Dict[str, Any]:
        try:
            info = self.datalab.get_info(issue_type)
            return info if info is not None else {}
        except (ValueError, KeyError):
            return {}


class LabelRecommendationGenerator(RecommendationGenerator):
    def generate(self) -> IssueRecommendations:
        label_info = self._safe_get_info("label")
        if not label_info:
            return IssueRecommendations(
                issue_type="label",
                recommendations=[],
                summary={
                    "total_label_issues": 0,
                    "high_priority": 0,
                    "medium_priority": 0,
                    "low_priority": 0,
                }
            )

        issues = self._safe_get_issues("label")
        if issues.empty:
            return IssueRecommendations(
                issue_type="label",
                recommendations=[],
                summary={
                    "total_label_issues": 0,
                    "high_priority": 0,
                    "medium_priority": 0,
                    "low_priority": 0,
                }
            )

        recommendations: List[SampleRecommendation] = []

        given_labels = label_info.get("given_label", [])
        predicted_labels = label_info.get("predicted_label", [])
        class_names = label_info.get("class_names", [])

        for idx, row in issues.iterrows():
            is_issue = row.get("is_label_issue", False)
            if pd.isna(is_issue):
                is_issue = False
            if not is_issue:
                continue

            score = row.get("label_score", 0.5)

            given_label = given_labels[idx] if idx < len(given_labels) else None
            predicted_label = predicted_labels[idx] if idx < len(predicted_labels) else None

            details = {}
            if given_label is not None:
                details["given_label"] = given_label
            if predicted_label is not None:
                details["predicted_label"] = predicted_label
            if class_names:
                if given_label is not None:
                    if isinstance(given_label, (int, np.integer)):
                        label_int = int(given_label)
                        if 0 <= label_int < len(class_names):
                            details["given_label_name"] = class_names[label_int]
                        else:
                            details["given_label_name"] = given_label
                    else:
                        details["given_label_name"] = given_label
                if predicted_label is not None:
                    if isinstance(predicted_label, (int, np.integer)):
                        label_int = int(predicted_label)
                        if 0 <= label_int < len(class_names):
                            details["predicted_label_name"] = class_names[label_int]
                        else:
                            details["predicted_label_name"] = predicted_label
                    else:
                        details["predicted_label_name"] = predicted_label

            priority = self._calculate_priority(score, {"high": 0.3, "medium": 0.6})
            confidence = self._calculate_confidence(score)

            suggested_action = f"Consider reviewing label for example {idx}."
            if predicted_label is not None and given_label != predicted_label:
                suggested_action += f" Current label: {given_label}, suggested label: {predicted_label}"

            recommendation = SampleRecommendation(
                example_index=int(idx),
                issue_type="label",
                recommendation_type=RecommendationType.LABEL_CORRECTION,
                priority=priority,
                confidence=confidence,
                details=details,
                suggested_action=suggested_action
            )
            recommendations.append(recommendation)

        summary = {
            "total_label_issues": len(recommendations),
            "high_priority": len([r for r in recommendations if r.priority == RecommendationPriority.HIGH]),
            "medium_priority": len([r for r in recommendations if r.priority == RecommendationPriority.MEDIUM]),
            "low_priority": len([r for r in recommendations if r.priority == RecommendationPriority.LOW]),
        }

        return IssueRecommendations(
            issue_type="label",
            recommendations=recommendations,
            summary=summary
        )


class OutlierRecommendationGenerator(RecommendationGenerator):
    def generate(self) -> IssueRecommendations:
        outlier_info = self._safe_get_info("outlier")
        if not outlier_info:
            return IssueRecommendations(
                issue_type="outlier",
                recommendations=[],
                summary={
                    "total_outlier_issues": 0,
                    "high_priority": 0,
                    "medium_priority": 0,
                    "low_priority": 0,
                }
            )

        issues = self._safe_get_issues("outlier")
        if issues.empty:
            return IssueRecommendations(
                issue_type="outlier",
                recommendations=[],
                summary={
                    "total_outlier_issues": 0,
                    "high_priority": 0,
                    "medium_priority": 0,
                    "low_priority": 0,
                }
            )

        recommendations: List[SampleRecommendation] = []

        nearest_neighbors = outlier_info.get("nearest_neighbor", [])
        distances = outlier_info.get("distance_to_nearest_neighbor", [])

        for idx, row in issues.iterrows():
            is_issue = row.get("is_outlier_issue", False)
            if pd.isna(is_issue):
                is_issue = False
            if not is_issue:
                continue

            score = row.get("outlier_score", 0.5)

            details = {}
            if idx < len(nearest_neighbors):
                try:
                    details["nearest_neighbor_index"] = int(nearest_neighbors[idx])
                except (ValueError, TypeError):
                    pass
            if idx < len(distances):
                try:
                    details["distance_to_nearest_neighbor"] = float(distances[idx])
                except (ValueError, TypeError):
                    pass

            priority = self._calculate_priority(score, {"high": 0.2, "medium": 0.5})
            confidence = self._calculate_confidence(score)

            suggested_action = f"Consider removing or reviewing outlier example {idx}."
            if details.get("distance_to_nearest_neighbor"):
                suggested_action += f" Distance to nearest neighbor: {details['distance_to_nearest_neighbor']:.4f}"

            recommendation = SampleRecommendation(
                example_index=int(idx),
                issue_type="outlier",
                recommendation_type=RecommendationType.REMOVE_SAMPLE,
                priority=priority,
                confidence=confidence,
                details=details,
                suggested_action=suggested_action
            )
            recommendations.append(recommendation)

        summary = {
            "total_outlier_issues": len(recommendations),
            "high_priority": len([r for r in recommendations if r.priority == RecommendationPriority.HIGH]),
            "medium_priority": len([r for r in recommendations if r.priority == RecommendationPriority.MEDIUM]),
            "low_priority": len([r for r in recommendations if r.priority == RecommendationPriority.LOW]),
        }

        return IssueRecommendations(
            issue_type="outlier",
            recommendations=recommendations,
            summary=summary
        )


class NearDuplicateRecommendationGenerator(RecommendationGenerator):
    def generate(self) -> IssueRecommendations:
        near_duplicate_info = self._safe_get_info("near_duplicate")
        if not near_duplicate_info:
            return IssueRecommendations(
                issue_type="near_duplicate",
                recommendations=[],
                summary={
                    "total_near_duplicate_sets": 0,
                    "high_priority": 0,
                    "medium_priority": 0,
                    "low_priority": 0,
                }
            )

        issues = self._safe_get_issues("near_duplicate")
        if issues.empty:
            return IssueRecommendations(
                issue_type="near_duplicate",
                recommendations=[],
                summary={
                    "total_near_duplicate_sets": 0,
                    "high_priority": 0,
                    "medium_priority": 0,
                    "low_priority": 0,
                }
            )

        recommendations: List[SampleRecommendation] = []

        near_duplicate_sets = near_duplicate_info.get("near_duplicate_sets", [])
        distances = near_duplicate_info.get("distance_to_nearest_neighbor", [])

        processed_sets = set()

        for idx, row in issues.iterrows():
            is_issue = row.get("is_near_duplicate_issue", False)
            if pd.isna(is_issue):
                is_issue = False
            if not is_issue:
                continue

            score = row.get("near_duplicate_score", 0.5)

            details = {}
            duplicate_set = []
            if idx < len(near_duplicate_sets):
                try:
                    duplicate_set = near_duplicate_sets[idx]
                    if isinstance(duplicate_set, np.ndarray):
                        duplicate_set = duplicate_set.tolist()
                    details["near_duplicate_indices"] = [int(i) for i in duplicate_set]
                except (ValueError, TypeError):
                    details["near_duplicate_indices"] = []

            if idx < len(distances):
                try:
                    details["distance_to_nearest_duplicate"] = float(distances[idx])
                except (ValueError, TypeError):
                    pass

            set_key = tuple(sorted([int(idx)] + details.get("near_duplicate_indices", [])))

            if set_key in processed_sets:
                continue

            processed_sets.add(set_key)

            priority = self._calculate_priority(score, {"high": 0.1, "medium": 0.4})
            confidence = self._calculate_confidence(score)

            all_indices = [int(idx)] + details.get("near_duplicate_indices", [])
            unique_indices = list(set(all_indices))

            suggested_action = f"Consider merging or reviewing near-duplicate examples: {unique_indices}."
            if details.get("distance_to_nearest_duplicate"):
                suggested_action += f" Distance between duplicates: {details['distance_to_nearest_duplicate']:.4f}"

            recommendation = SampleRecommendation(
                example_index=int(idx),
                issue_type="near_duplicate",
                recommendation_type=RecommendationType.MERGE_DUPLICATES,
                priority=priority,
                confidence=confidence,
                details=details,
                suggested_action=suggested_action
            )
            recommendations.append(recommendation)

        summary = {
            "total_near_duplicate_sets": len(recommendations),
            "high_priority": len([r for r in recommendations if r.priority == RecommendationPriority.HIGH]),
            "medium_priority": len([r for r in recommendations if r.priority == RecommendationPriority.MEDIUM]),
            "low_priority": len([r for r in recommendations if r.priority == RecommendationPriority.LOW]),
        }

        return IssueRecommendations(
            issue_type="near_duplicate",
            recommendations=recommendations,
            summary=summary
        )


class DataValuationRecommendationGenerator(RecommendationGenerator):
    def generate(self) -> IssueRecommendations:
        data_valuation_info = self._safe_get_info("data_valuation")
        if not data_valuation_info:
            return IssueRecommendations(
                issue_type="data_valuation",
                recommendations=[],
                summary={
                    "total_low_value_examples": 0,
                    "high_priority": 0,
                    "medium_priority": 0,
                    "low_priority": 0,
                }
            )

        issues = self._safe_get_issues("data_valuation")
        if issues.empty:
            return IssueRecommendations(
                issue_type="data_valuation",
                recommendations=[],
                summary={
                    "total_low_value_examples": 0,
                    "high_priority": 0,
                    "medium_priority": 0,
                    "low_priority": 0,
                }
            )

        recommendations: List[SampleRecommendation] = []

        for idx, row in issues.iterrows():
            is_issue = row.get("is_data_valuation_issue", False)
            if pd.isna(is_issue):
                is_issue = False
            if not is_issue:
                continue

            score = row.get("data_valuation_score", 0.5)

            details = {
                "valuation_score": float(score) if not pd.isna(score) else 0.5,
            }

            priority = self._calculate_priority(score, {"high": 0.3, "medium": 0.5})
            confidence = self._calculate_confidence(score)

            suggested_action = f"Consider reviewing low-value example {idx}."
            suggested_action += f" Valuation score: {score:.4f}"

            recommendation = SampleRecommendation(
                example_index=int(idx),
                issue_type="data_valuation",
                recommendation_type=RecommendationType.REVIEW_PRIORITY,
                priority=priority,
                confidence=confidence,
                details=details,
                suggested_action=suggested_action
            )
            recommendations.append(recommendation)

        recommendations.sort(key=lambda r: r.details.get("valuation_score", 1.0))

        summary = {
            "total_low_value_examples": len(recommendations),
            "high_priority": len([r for r in recommendations if r.priority == RecommendationPriority.HIGH]),
            "medium_priority": len([r for r in recommendations if r.priority == RecommendationPriority.MEDIUM]),
            "low_priority": len([r for r in recommendations if r.priority == RecommendationPriority.LOW]),
        }

        return IssueRecommendations(
            issue_type="data_valuation",
            recommendations=recommendations,
            summary=summary
        )


class AllRecommendations:
    def __init__(self, recommendations_by_type: Dict[str, IssueRecommendations]):
        self._recommendations_by_type = recommendations_by_type

    def get(self, issue_type: Optional[str] = None) -> Union[IssueRecommendations, Dict[str, IssueRecommendations]]:
        if issue_type:
            return self._recommendations_by_type.get(issue_type, IssueRecommendations(issue_type=issue_type))
        return self._recommendations_by_type

    def to_dataframe(self, issue_type: Optional[str] = None, ensure_columns: bool = True) -> pd.DataFrame:
        if issue_type:
            recs = self._recommendations_by_type.get(issue_type)
            if recs:
                return recs.to_dataframe(ensure_columns=ensure_columns)
            if ensure_columns:
                return pd.DataFrame(columns=[
                    "example_index", "issue_type", "recommendation_type", 
                    "priority", "confidence", "suggested_action"
                ])
            return pd.DataFrame()

        all_dfs = []
        for itype, recs in self._recommendations_by_type.items():
            df = recs.to_dataframe(ensure_columns=False)
            if not df.empty:
                all_dfs.append(df)

        if not all_dfs:
            if ensure_columns:
                return pd.DataFrame(columns=[
                    "example_index", "issue_type", "recommendation_type", 
                    "priority", "confidence", "suggested_action"
                ])
            return pd.DataFrame()

        result = pd.concat(all_dfs, ignore_index=True)
        
        if ensure_columns:
            base_columns = ["example_index", "issue_type", "recommendation_type", "priority", "confidence", "suggested_action"]
            for col in base_columns:
                if col not in result.columns:
                    result[col] = pd.NA
        
        return result

    @property
    def summary(self) -> Dict[str, Any]:
        summary = {}
        for issue_type, recs in self._recommendations_by_type.items():
            summary[issue_type] = recs.summary
        return summary

    def get_high_priority(self) -> List[SampleRecommendation]:
        all_high_priority = []
        for recs in self._recommendations_by_type.values():
            all_high_priority.extend(recs.get_high_priority())
        return sorted(all_high_priority, key=lambda r: r.confidence, reverse=True)
