from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Dict

import numpy as np
import pandas as pd
from cleanlab.datalab.internal.issue_manager import IssueManager

if TYPE_CHECKING:  # pragma: no cover
    from cleanlab.datalab.datalab import Datalab
    from cleanlab.datalab.internal.data import Data


class ClassImbalanceIssueManager(IssueManager):
    """Manages issues related to imbalance class examples.

    Parameters
    ----------
    datalab:
        The Datalab instance that this issue manager searches for issues in.

    threshold:
        Minimum fraction of samples of each class that are present in a dataset without class imbalance.

    """

    description: ClassVar[str] = (
        """Examples belonging to the most under-represented class in the dataset."""
    )

    issue_name: ClassVar[str] = "class_imbalance"
    verbosity_levels = {
        0: ["Rarest Class"],
        1: [],
        2: [],
    }

    extra_column_mapping: ClassVar[Dict[str, str]] = {
        "given_label": "given_label",
    }
    """Mapping from info dictionary keys to DataFrame column names for extra columns
    that should be included when get_issues() is called for this issue type.
    """

    def __init__(self, datalab: Datalab, threshold: float = 0.1, **_):
        super().__init__(datalab)
        self.threshold = threshold

    def find_issues(
        self,
        **kwargs,
    ) -> None:
        labels = self.datalab.labels
        if not isinstance(labels, np.ndarray):
            error_msg = (
                f"Expected labels to be a numpy array of shape (n_samples,) to use with ClassImbalanceIssueManager, "
                f"but got {type(labels)} instead."
            )
            raise TypeError(error_msg)
        K = len(self.datalab.class_names)
        class_probs = np.bincount(labels) / len(labels)
        rarest_class_idx = int(np.argmin(class_probs))
        # solely one class is identified as rarest, ties go to class w smaller integer index
        scores = np.where(labels == rarest_class_idx, class_probs[rarest_class_idx], 1)
        imbalance_exists = class_probs[rarest_class_idx] < self.threshold * (1 / K)
        rarest_class_issue = rarest_class_idx if imbalance_exists else -1
        is_issue_column = labels == rarest_class_issue
        rarest_class_name = self.datalab._label_map.get(rarest_class_issue, "NA")

        self.issues = pd.DataFrame(
            {
                f"is_{self.issue_name}_issue": is_issue_column,
                self.issue_score_key: scores,
            },
        )
        self.summary = self.make_summary(score=class_probs[rarest_class_idx])
        self.info = self.collect_info(class_name=rarest_class_name, labels=labels)

    def collect_info(self, class_name: str, labels: np.ndarray) -> dict:
        params_dict = {
            "threshold": self.threshold,
            "Rarest Class": class_name,
            "given_label": labels,
        }
        info_dict = {**params_dict}
        return info_dict

    @classmethod
    def process_info(cls, info: Dict[str, Any], data: "Data") -> Dict[str, Any]:
        """Processes the info dictionary for class imbalance issues.

        This method converts integer labels to string labels using the label map
        from the Data object, and adds class_names to the info dictionary.

        Parameters
        ----------
        info : Dict[str, Any]
            The raw info dictionary containing integer labels.

        data : Data
            The Data object containing the label map.

        Returns
        -------
        Dict[str, Any]
            The processed info dictionary with string labels and class_names.
        """
        if data.labels.is_available is False:
            raise ValueError(
                "The labels are not available. "
                "Most likely, no label column was provided when creating the Data object."
            )

        label_map = data.labels.label_map
        if not label_map:
            raise ValueError("The label map is not available.")

        labels = info.get("given_label", None)
        if labels is not None:
            info["given_label"] = np.vectorize(label_map.get)(labels)

        info["class_names"] = list(label_map.values())
        return info
