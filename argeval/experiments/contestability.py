"""Contestability experiment API for ArgEval outputs."""

import json
import random
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from jsonschema import ValidationError
from jsonschema.validators import Draft202012Validator

from argeval.models import (
    TOPIC_ARGUMENT_ID,
    ArgEvalMiningResult,
    ArgEvalRecommender,
    ArgEvalRecommendationResult,
    BackgroundKnowledge,
    GeneralArgumentationFramework,
)
from argeval.ontology import TreatmentOntology
from argeval.utils import TokenUsage
from argeval.vignettes import Vignette
from argeval.vignettes.types import VignetteGenerations
from .metrics import compute_all_metrics
from .runner import ExperimentResult


def select_low_performing_sample(
    experiment_result: ExperimentResult,
    metrics: list[Literal["accuracy", "ndcg"]] | None = None,
    quantile_threshold: float = 0.1,
    seed: int = 42,
) -> tuple[int, Vignette, ArgEvalRecommendationResult]:
    """Select a random sample from the lowest quantile of performance.

    Args:
        experiment_result: The experiment result to select from.
        metrics: List of metrics to use for selection ("accuracy" and/or "ndcg").
            Samples in the lowest quantile for ANY of these metrics are eligible.
            If None, defaults to ["accuracy"].
        quantile_threshold: Quantile threshold (default 0.2 for lowest 20%).
        seed: Random seed for reproducibility (default: 42).

    Returns:
        Tuple of (sample_index, vignette, recommendation_result).

    Raises:
        ValueError: If no ArgEval results found or no samples in low quantile.
    """
    if metrics is None:
        metrics = ["accuracy"]

    random.seed(seed)

    # Verify we have ArgEval results
    for _, result in experiment_result.recommendations:
        if not isinstance(result, ArgEvalRecommendationResult):
            raise ValueError(
                f"Expected ArgEvalRecommendationResult, got {type(result).__name__}"
            )
        break

    # Collect low-performing sample indices across all specified metrics
    low_performing_indices: set[int] = set()

    for metric in metrics:
        # Get pre-computed scores from experiment metrics
        if metric == "accuracy":
            if "individual_accuracies" not in experiment_result.metrics:
                raise ValueError(
                    "Metric 'individual_accuracies' not found in experiment result. "
                    "Please recompute metrics if needed."
                )
            scores = experiment_result.metrics["individual_accuracies"]
        elif metric == "ndcg":
            if "individual_scores" not in experiment_result.metrics:
                raise ValueError(
                    "Metric 'individual_scores' not found in experiment result. "
                    "Please recompute metrics if needed."
                )
            scores = experiment_result.metrics["individual_scores"]
        else:
            raise ValueError(f"Unknown metric: {metric}")

        # Calculate quantile threshold for this metric
        threshold = np.quantile(scores, quantile_threshold)

        # Find samples below threshold and add to set (ensures no duplicates)
        for i, score in enumerate(scores):
            if score <= threshold:
                low_performing_indices.add(i)

    if not low_performing_indices:
        raise ValueError(
            f"No samples found in lowest {quantile_threshold} quantile "
            f"for metrics: {metrics}"
        )

    # Random selection from eligible samples
    selected_idx = random.choice(sorted(low_performing_indices))
    vignette, result = experiment_result.recommendations[selected_idx]

    return selected_idx, vignette, cast(ArgEvalRecommendationResult, result)


def instantiate_for_sample(
    mining_result: ArgEvalMiningResult,
    patient_parameters: dict[str, Any],
    treatment_ids: list[str] | None = None,
) -> ArgEvalMiningResult:
    """Create frameworks with only arguments applicable to the patient.

    Args:
        mining_result: Original mining result with general frameworks.
        patient_parameters: Patient parameters for instantiation.
        treatment_ids: Specific treatment IDs to instantiate (None for all).

    Returns:
        New ArgEvalMiningResult with instantiated frameworks (as GeneralAFs).
    """
    if treatment_ids is None:
        treatment_ids = list(mining_result.treatment_frameworks.keys())

    instantiated_frameworks: dict[str, GeneralArgumentationFramework] = {}

    for treatment_id in treatment_ids:
        if treatment_id not in mining_result.treatment_frameworks:
            continue

        general_af = mining_result.treatment_frameworks[treatment_id]

        # Create new framework with same root properties
        instantiated = GeneralArgumentationFramework(
            treatment_id=treatment_id,
            claim=general_af.claim,
            root_base_score=general_af.root_base_score,
        )

        # First, determine which arguments satisfy their conditions
        active_arg_ids: set[str] = set()
        for arg_id, arg in general_af.arguments.items():
            try:
                validator = Draft202012Validator(arg.condition.json_schema)
                validator.validate(patient_parameters)
                active_arg_ids.add(arg_id)
            except ValidationError:
                continue

        # Perform cascade removal, removing arguments whose targets have been removed.
        target_of: dict[str, str] = {}
        for rel in general_af.relations:
            target_of[rel.source_id] = rel.target_id

        # The root is always present
        present_ids = active_arg_ids | {TOPIC_ARGUMENT_ID}

        # Progressively remove arguments whose targets are not present until
        # none are left.
        changed = True
        while changed:
            changed = False
            to_remove: set[str] = set()
            for arg_id in active_arg_ids:
                if arg_id in target_of and target_of[arg_id] not in present_ids:
                    to_remove.add(arg_id)
            if to_remove:
                active_arg_ids -= to_remove
                present_ids -= to_remove
                changed = True

        # Build instantiated framework with active arguments
        for arg_id in active_arg_ids:
            instantiated.arguments[arg_id] = deepcopy(general_af.arguments[arg_id])

        # Filter relations to only include those between active arguments
        for relation in general_af.relations:
            if relation.source_id in active_arg_ids:
                instantiated.relations.append(deepcopy(relation))

        instantiated_frameworks[treatment_id] = instantiated

    return ArgEvalMiningResult(
        treatment_frameworks=instantiated_frameworks,
        patient_parameter_schema=mining_result.patient_parameter_schema,
        token_usage=mining_result.token_usage,
    )


def export_framework_for_visualization(
    framework: GeneralArgumentationFramework,
    output_path: Path,
) -> None:
    """Export framework in format for external visualization tool.

    Args:
        framework: Framework to export.
        output_path: Path to write JSON file.
    """
    arguments_dict = {}
    attacks = []
    supports = []

    # Add root/topic argument (always named "topic" for visualization software)
    root_weight = int(framework.root_base_score * 100)
    arguments_dict["topic"] = {
        "name": "topic",
        "argument": framework.claim,
        "initial_weight": root_weight,
        "strength": root_weight,
        "provenance": "topic",
    }

    # Add all arguments
    for arg_id, arg in framework.arguments.items():
        weight = int(arg.base_score * 100)
        # Combine ID, text, and condition in the argument field
        argument_text = f"{arg.text}"
        if arg.condition.description != "Always applicable":
            argument_text += f" [When: {arg.condition.description}]"

        arguments_dict[arg_id] = {
            "name": arg_id,
            "argument": argument_text,
            "initial_weight": weight,
            "strength": weight,
            "provenance": "agent",
        }

    # Process relations
    for relation in framework.relations:
        # Map treatment_id to "topic" if needed (for visualization compatibility)
        source = relation.source_id
        target = (
            relation.target_id
            if relation.target_id != framework.treatment_id
            else "topic"
        )

        relation_tuple = [source, target]
        if relation.type == "attack":
            attacks.append(relation_tuple)
        else:
            supports.append(relation_tuple)

    output = {
        "arguments": arguments_dict,
        "attacks": attacks,
        "supports": supports,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)


def export_contestability_bundle(
    mining_result: ArgEvalMiningResult,
    sample_idx: int,
    vignette: Vignette,
    recommendation_result: ArgEvalRecommendationResult,
    output_dir: Path,
) -> None:
    """Export complete bundle for contestability experiment.

    Creates:
    - mining_result.json: The instantiated mining result (editable)
    - mining_result_reference.json: Reference copy (for comparison)
    - visualization/treatment_<id>.json: Visualization format for each treatment
    - metadata.json: Sample information including the original recommendation

    Args:
        mining_result: Instantiated mining result to export.
        sample_idx: Index of the sample in the original experiment.
        vignette: The patient vignette.
        recommendation_result: The original recommendation result for this sample.
        output_dir: Directory to write files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Export mining result (editable copy)
    mining_result.save_to_json(output_dir / "mining_result.json")

    # Export reference copy (for comparison)
    mining_result.save_to_json(output_dir / "mining_result_reference.json")

    # Export visualizations
    viz_dir = output_dir / "visualization"
    for treatment_id, framework in mining_result.treatment_frameworks.items():
        export_framework_for_visualization(
            framework, viz_dir / f"treatment_{treatment_id}.json"
        )

    # Export metadata including the full recommendation result
    metadata = {
        "sample_index": sample_idx,
        "vignette": vignette.vignette,
        "parameters": vignette.parameters,
        "condition": vignette.condition,
        "treatment_ids": list(mining_result.treatment_frameworks.keys()),
        "original_recommendation": recommendation_result.model_dump(),
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def merge_contested_frameworks(
    original_result: ArgEvalMiningResult,
    contested_result: ArgEvalMiningResult,
) -> ArgEvalMiningResult:
    """Merge contested frameworks back into original mining result.

    Updates arguments/relations from contested frameworks while keeping
    arguments not present in the contested version unchanged.

    Args:
        original_result: Original complete mining result.
        contested_result: Contested version (subset of treatments/arguments).

    Returns:
        New ArgEvalMiningResult with merged frameworks.
    """
    merged_frameworks: dict[str, GeneralArgumentationFramework] = {}

    for (
        treatment_id,
        original_framework,
    ) in original_result.treatment_frameworks.items():
        if treatment_id not in contested_result.treatment_frameworks:
            # No changes for this treatment, keep original
            merged_frameworks[treatment_id] = deepcopy(original_framework)
            continue

        contested_framework = contested_result.treatment_frameworks[treatment_id]

        # Create merged framework starting with original
        merged = GeneralArgumentationFramework(
            treatment_id=treatment_id,
            claim=original_framework.claim,
            root_base_score=contested_framework.root_base_score,  # Use updated root
        )

        # Track which arguments were in the contested version
        contested_arg_ids = set(contested_framework.arguments.keys())

        # Add all arguments: contested versions override originals
        for arg_id, arg in original_framework.arguments.items():
            if arg_id in contested_arg_ids:
                # Use contested version
                merged.arguments[arg_id] = deepcopy(
                    contested_framework.arguments[arg_id]
                )
            else:
                # Keep original (was not part of instantiation)
                merged.arguments[arg_id] = deepcopy(arg)

        # Merge relations: use contested relations where available
        contested_relations = {
            (r.source_id, r.target_id, r.type): r for r in contested_framework.relations
        }

        for relation in original_framework.relations:
            key = (relation.source_id, relation.target_id, relation.type)
            if key in contested_relations:
                # Use contested version
                merged.relations.append(deepcopy(contested_relations[key]))
            elif relation.source_id not in contested_arg_ids:
                # Keep original if source wasn't in contested version
                merged.relations.append(deepcopy(relation))
            # else: skip - was in contested version but removed

        merged_frameworks[treatment_id] = merged

    # Use contested schema if provided, otherwise keep original
    merged_schema = (
        contested_result.patient_parameter_schema
        if contested_result.patient_parameter_schema
        else original_result.patient_parameter_schema
    )

    return ArgEvalMiningResult(
        treatment_frameworks=merged_frameworks,
        patient_parameter_schema=merged_schema,
        token_usage=original_result.token_usage,  # Keep original token usage
    )


def reevaluate_with_contested_frameworks(
    original_experiment: ExperimentResult,
    contested_mining_result: ArgEvalMiningResult,
    vignette_generations: VignetteGenerations,
    treatment_ontology: TreatmentOntology,
    background_knowledge: BackgroundKnowledge,
    api_base_url: str = "http://localhost:8000/v1",
    verbose: bool = True,
) -> ExperimentResult:
    """Re-run recommender with contested frameworks on all samples.

    Args:
        original_experiment: Original experiment result.
        contested_mining_result: Updated mining result after contestation.
        vignette_generations: Vignette dataset.
        treatment_ontology: Treatment ontology.
        background_knowledge: Background knowledge (not used but needed for API).
        api_base_url: API base URL for vLLM server (default: http://localhost:8000/v1).
        verbose: Whether to print progress.

    Returns:
        New ExperimentResult with updated recommendations and metrics.
    """
    # Create recommender with contested mining result
    recommender = ArgEvalRecommender(
        mining_result=contested_mining_result,
        model_id=original_experiment.config.vllm_config.model_id,
        semantics=original_experiment.config.semantics,
        conservativeness=original_experiment.config.conservativeness,
        max_tokens=original_experiment.config.max_tokens,
        temperature=original_experiment.config.temperature,
        reasoning_effort=original_experiment.config.reasoning_effort,
        api_base_url=api_base_url,
        api_key="EMPTY",
    )

    # Re-run on all vignettes
    recommendations = recommender.recommend_treatments_for_generations(
        vignette_generations=vignette_generations,
        treatment_ontology=treatment_ontology,
        background_knowledge=background_knowledge,
        verbose=verbose,
        max_workers=original_experiment.config.max_workers,
    )

    # Compute new metrics
    metrics = compute_all_metrics(cast(list, recommendations), verbose=verbose)

    # Calculate total token usage (mining + inference)
    total_usage = TokenUsage()
    total_usage += contested_mining_result.token_usage
    for _, result in recommendations:
        total_usage += result.token_usage

    return ExperimentResult(
        config=original_experiment.config,
        recommendations=cast(list, recommendations),
        metrics=metrics,
        token_usage=total_usage,
        mining_result=contested_mining_result,
        execution_time=0.0,  # Not tracking execution time for re-evaluation
    )
