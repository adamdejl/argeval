"""Evaluation metrics for treatment recommendation systems."""

from typing import Any, Protocol

import numpy as np
from sklearn.metrics import ndcg_score

from argeval.models.types import RecommendationResult
from argeval.vignettes import Vignette
from .labels import RecommendationLabel, get_ground_truth_treatment_labels


class MetricCalculator(Protocol):
    """Protocol for metric calculation functions."""

    def __call__(
        self,
        recommendations: list[tuple[Vignette, RecommendationResult]],
        verbose: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Calculate metric(s) on the given recommendations.

        Args:
            recommendations: List of (vignette, recommendation_result) tuples.
            verbose: Whether to print detailed information.
            **kwargs: Additional keyword arguments for metric computation.

        Returns:
            Dictionary containing computed metric results.
        """
        ...


RELEVANCE_SCORE_MAP = {
    RecommendationLabel.RECOMMENDED: 2.0,
    RecommendationLabel.MAYBE_RECOMMENDED: 1.0,
    RecommendationLabel.NOT_RECOMMENDED: 0.0,
}


def compute_patient_ndcg(
    patient_vignette: Vignette,
    recommendation_result: RecommendationResult,
    relevance_score_map: dict[RecommendationLabel, float] = RELEVANCE_SCORE_MAP,
    k: int | None = None,
) -> float:
    """Compute NDCG score for a single patient.

    Note: If no option is recommended (i.e., all have relevance score of 0), we define the NDCG
    as 1.0 given that the model ranking is vacuously perfect in this case (there are no relevant
    items to rank so any ranking is equally good).

    Args:
        patient_vignette: The vignette containing patient information.
        recommendation_result: The recommendation result containing predicted scores.
        relevance_score_map: A mapping from RecommendationLabel to numerical relevance scores.
        k: If specified, compute NDCG@k (only consider top-k predictions).

    Returns:
        NDCG score for this patient.
    """
    # Get ground truth labels for this patient
    ground_truth_labels = get_ground_truth_treatment_labels(patient_vignette.parameters)

    predicted_scores = recommendation_result.treatment_scores
    assert set(predicted_scores.keys()) == set(ground_truth_labels.keys()), (
        "Treatment IDs in recommendation result do not match ground truth labels."
    )

    # Sort treatment IDs to ensure consistent ordering
    treatment_ids = sorted(ground_truth_labels.keys())

    # Create aligned arrays
    y_true = np.array(
        [relevance_score_map[ground_truth_labels[tid]] for tid in treatment_ids]
    ).reshape(1, -1)
    y_score = np.array([predicted_scores[tid] for tid in treatment_ids]).reshape(1, -1)

    if np.allclose(y_true, 0):
        # The ranking is perfect if no decisions are recommended (all relevance scores are 0).
        return 1.0

    return ndcg_score(y_true, y_score, k=k)


def compute_average_ndcg(
    recommendations: list[tuple[Vignette, RecommendationResult]],
    verbose: bool = False,
    *,
    relevance_score_map: dict[RecommendationLabel, float] = RELEVANCE_SCORE_MAP,
    k: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compute average NDCG score across multiple patient recommendations.

    Note: If no option is recommended (i.e., all have relevance score of 0), we define the NDCG
    as 1.0 given that the model ranking is vacuously perfect in this case (there are no relevant
    items to rank so any ranking is equally good).

    Args:
        recommendations: List of tuples containing (vignette, recommendation_result)
            from the recommend_treatments_for_generations method.
        verbose: If True, print detailed information for each patient.
        relevance_score_map: A mapping from RecommendationLabel to numerical relevance scores.
        k: If specified, compute NDCG@k (only consider top-k predictions).

    Returns:
        Dictionary containing:
            - average_ndcg: The average NDCG score across all patients.
            - individual_scores: List of NDCG scores for each patient.
            - num_patients: Total number of patients evaluated.
            - k: The value of k used for NDCG computation (None if not applicable).
    """
    ndcg_scores: list[float] = []

    for i, (vignette, result) in enumerate(recommendations):
        ndcg = compute_patient_ndcg(
            patient_vignette=vignette,
            recommendation_result=result,
            relevance_score_map=relevance_score_map,
            k=k,
        )

        ndcg_scores.append(ndcg)

    average_ndcg = np.mean(ndcg_scores) if ndcg_scores else 0.0

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"Average NDCG{'@' + str(k) if k else ''}: {average_ndcg:.4f}")
        print(f"{'=' * 60}")

    return {
        "average_ndcg": average_ndcg,
        "individual_scores": ndcg_scores,
        "num_patients": len(recommendations),
        "k": k,
    }


def compute_patient_accuracy(
    patient_vignette: Vignette,
    recommendation_result: RecommendationResult,
    range_recommended: tuple[float, float] = (0.5, 1.0),
    range_maybe_recommended: tuple[float, float] = (0.25, 0.75),
    range_not_recommended: tuple[float, float] = (0.0, 0.5),
) -> float:
    """Compute accuracy for a single patient.

    Accuracy is defined as the proportion of treatments for which the model's
    binary recommendation (recommended vs. not recommended) matches the ground truth.

    Args:
        patient_vignette: The vignette containing patient information.
        recommendation_result: The recommendation result containing predicted scores.

    Returns:
        Accuracy score for this patient (between 0 and 1).
    """
    # Get ground truth labels for this patient
    ground_truth_labels = get_ground_truth_treatment_labels(patient_vignette.parameters)

    predicted_scores = recommendation_result.treatment_scores
    assert set(predicted_scores.keys()) == set(ground_truth_labels.keys()), (
        "Treatment IDs in recommendation result do not match ground truth labels."
    )

    correct_predictions = 0
    total_treatments = len(ground_truth_labels)

    for tid, true_label in ground_truth_labels.items():
        score = predicted_scores[tid]

        if true_label == RecommendationLabel.RECOMMENDED:
            is_correct = range_recommended[0] <= score <= range_recommended[1]
        elif true_label == RecommendationLabel.MAYBE_RECOMMENDED:
            is_correct = (
                range_maybe_recommended[0] <= score <= range_maybe_recommended[1]
            )
        else:
            is_correct = range_not_recommended[0] <= score <= range_not_recommended[1]

        if is_correct:
            correct_predictions += 1

    accuracy = correct_predictions / total_treatments if total_treatments > 0 else 0.0
    return accuracy


def compute_average_accuracy(
    recommendations: list[tuple[Vignette, RecommendationResult]],
    verbose: bool = False,
    *,
    range_recommended: tuple[float, float] = (0.5, 1.0),
    range_maybe_recommended: tuple[float, float] = (0.25, 0.75),
    range_not_recommended: tuple[float, float] = (0.0, 0.5),
    **kwargs: Any,
) -> dict[str, Any]:
    """Compute average accuracy across multiple patient recommendations.

    Args:
        recommendations: List of tuples containing (vignette, recommendation_result)
            from the recommend_treatments_for_generations method.
        verbose: If True, print detailed information for each patient.
        range_recommended: Score range for considering a treatment as correctly recommended.
        range_maybe_recommended: Score range for considering a treatment as correctly maybe recommended.
        range_not_recommended: Score range for considering a treatment as correctly not recommended.

    Returns:
        Dictionary containing:
            - average_accuracy: The average accuracy score across all patients.
            - individual_accuracies: List of accuracy scores for each patient.
            - num_patients: Total number of patients evaluated.
    """
    accuracies: list[float] = []

    for i, (vignette, result) in enumerate(recommendations):
        accuracy = compute_patient_accuracy(
            patient_vignette=vignette,
            recommendation_result=result,
            range_recommended=range_recommended,
            range_maybe_recommended=range_maybe_recommended,
            range_not_recommended=range_not_recommended,
        )

        accuracies.append(accuracy)

    average_accuracy = np.mean(accuracies) if accuracies else 0.0

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"Average Accuracy: {average_accuracy:.4f}")
        print(f"{'=' * 60}")

    return {
        "average_accuracy": average_accuracy,
        "individual_accuracies": accuracies,
        "num_patients": len(recommendations),
    }


ALL_METRICS: dict[str, MetricCalculator] = {
    "ndcg": compute_average_ndcg,
    "accuracy": compute_average_accuracy,
}


def compute_all_metrics(
    recommendations: list[tuple[Vignette, RecommendationResult]],
    verbose: bool = False,
    metric_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compute specified metrics for the given recommendations.

    Args:
        recommendations: List of (vignette, recommendation_result) tuples.
        verbose: Whether to print detailed information during metric computation.
        metric_names: Optional list of specific metrics to compute. If None, computes all.
    """
    if metric_names is None:
        metric_names = list(ALL_METRICS.keys())

    results: dict[str, Any] = {}

    for name in metric_names:
        if name not in ALL_METRICS:
            raise ValueError(
                f"Metric '{name}' is not available. Available metrics: {list(ALL_METRICS.keys())}"
            )

        if verbose:
            print(f"\nComputing metric: {name}...")

        metric_calculator = ALL_METRICS[name]
        metric_result = metric_calculator(
            recommendations=recommendations, verbose=verbose
        )
        results.update(metric_result)

    return results
