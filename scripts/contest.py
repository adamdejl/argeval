#!/usr/bin/env python3
"""Script for contestability experiments on ArgEval outputs.

This script provides tools to:
1. Select low-performing samples from experiment results
2. Export instantiated frameworks for manual editing
3. Merge edited frameworks back and re-evaluate

Usage:
    # Select a low-performing sample and export
    python scripts/contest.py select <experiment_result.json> \
        --output-dir outputs/contestability/sample_001 \
        --metrics accuracy ndcg \
        --seed 42

    # Merge contested frameworks and re-evaluate
    python scripts/contest.py evaluate <experiment_result.json> \
        --contested-dir outputs/contestability/sample_001 \
        --vignettes outputs/vignettes/gbm_vignettes.json \
        --ontology outputs/treatments/gbm_filtered_leaves.json \
        --guidelines outputs/guidelines/ \
        --output outputs/contestability/sample_001_reevaluated.json \
        --api-base-url http://localhost:8000/v1
"""

import argparse
import json
from pathlib import Path

from argeval.experiments import (
    ExperimentResult,
    export_contestability_bundle,
    instantiate_for_sample,
    merge_contested_frameworks,
    reevaluate_with_contested_frameworks,
    select_low_performing_sample,
)
from argeval.extraction import ExtractionResult
from argeval.models import ArgEvalMiningResult, BackgroundKnowledge
from argeval.ontology import TreatmentOntology
from argeval.vignettes import VignetteGenerations


def cmd_select(args: argparse.Namespace) -> int:
    """Handle the 'select' subcommand."""
    result_path = Path(args.experiment_result)
    output_dir = Path(args.output_dir)

    print(f"Loading experiment result from: {result_path}")
    with open(result_path, "r") as f:
        data = json.load(f)
    experiment_result = ExperimentResult(**data)

    if experiment_result.mining_result is None:
        print("Error: Experiment result does not contain mining result.")
        print("This script only works with ArgEval experiments.")
        return 1

    print("\nSelecting low-performing sample...")
    print(f"  Metrics: {', '.join(args.metrics)}")
    print(f"  Quantile threshold: {args.quantile}")
    print(f"  Random seed: {args.seed}")

    try:
        sample_idx, vignette, recommendation = select_low_performing_sample(
            experiment_result,
            metrics=args.metrics,
            quantile_threshold=args.quantile,
            seed=args.seed,
        )
    except ValueError as e:
        print(f"Error: {e}")
        return 1

    print(f"\nSelected sample index: {sample_idx}")
    print(f"  Patient parameters: {vignette.parameters}")

    # Show scores for this sample
    if "individual_accuracies" in experiment_result.metrics:
        acc = experiment_result.metrics["individual_accuracies"][sample_idx]
        print(f"  Accuracy: {acc:.4f}")
    if "individual_scores" in experiment_result.metrics:
        ndcg = experiment_result.metrics["individual_scores"][sample_idx]
        print(f"  NDCG: {ndcg:.4f}")

    # Instantiate frameworks for this sample
    print("\nInstantiating frameworks for selected patient...")
    instantiated_result = instantiate_for_sample(
        mining_result=experiment_result.mining_result,
        patient_parameters=recommendation.patient_parameters,
    )

    total_args = sum(
        len(fw.arguments)
        for fw in experiment_result.mining_result.treatment_frameworks.values()
    )
    instantiated_args = sum(
        len(fw.arguments) for fw in instantiated_result.treatment_frameworks.values()
    )
    print(f"  Arguments: {instantiated_args} / {total_args} applicable")

    # Export bundle
    print(f"\nExporting contestability bundle to: {output_dir}")
    export_contestability_bundle(
        mining_result=instantiated_result,
        sample_idx=sample_idx,
        vignette=vignette,
        recommendation_result=recommendation,
        output_dir=output_dir,
    )

    print("\nExport complete. Files created:")
    print(f"  - {output_dir / 'mining_result.json'} (editable)")
    print(f"  - {output_dir / 'mining_result_reference.json'} (reference)")
    print(f"  - {output_dir / 'metadata.json'}")
    print(f"  - {output_dir / 'visualization/'} (frameworks for each treatment)")
    print("\nYou can now edit the mining_result.json file to contest the output.")
    print("The mining_result_reference.json is provided for comparison.")
    print("When done, use the 'evaluate' command to re-run with contested frameworks.")

    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Handle the 'evaluate' subcommand."""
    result_path = Path(args.experiment_result)
    contested_dir = Path(args.contested_dir)
    output_path = Path(args.output)

    # Load original experiment
    print(f"Loading original experiment from: {result_path}")
    with open(result_path, "r") as f:
        data = json.load(f)
    original_experiment = ExperimentResult(**data)

    if original_experiment.mining_result is None:
        print("Error: Original experiment does not contain mining result.")
        return 1

    # Load contested mining result
    contested_path = contested_dir / "mining_result.json"
    print(f"Loading contested frameworks from: {contested_path}")
    if not contested_path.exists():
        print(f"Error: Contested mining result not found at {contested_path}")
        return 1

    contested_result = ArgEvalMiningResult.load_from_json(contested_path)

    # Merge contested frameworks back into original
    print("\nMerging contested frameworks with original...")
    merged_result = merge_contested_frameworks(
        original_result=original_experiment.mining_result,
        contested_result=contested_result,
    )

    # Count changes
    metadata_path = contested_dir / "metadata.json"
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    sample_idx = metadata["sample_index"]

    print(
        f"  Merged frameworks for {len(merged_result.treatment_frameworks)} treatment(s)"
    )

    # Load additional data needed for re-evaluation
    print("\nLoading dataset and knowledge...")
    vignettes_path = Path(args.vignettes)
    ontology_path = Path(args.ontology)

    with open(vignettes_path, "r") as f:
        vignettes = VignetteGenerations(**json.load(f))

    with open(ontology_path, "r") as f:
        ontology = TreatmentOntology(**json.load(f))

    # Load background knowledge
    guidelines_dir = Path(args.guidelines)
    if not guidelines_dir.exists():
        print(f"Error: Guidelines directory not found: {guidelines_dir}")
        return 1

    extraction_results = []
    for guideline_file in guidelines_dir.glob("*.json"):
        with open(guideline_file, "r") as f:
            extraction_results.append(ExtractionResult(**json.load(f)))

    background_knowledge = BackgroundKnowledge.from_extraction_results(
        extraction_results
    )

    # Re-evaluate
    print("\nRe-evaluating with contested frameworks...")
    print(f"  Using API base URL: {args.api_base_url}")
    new_experiment = reevaluate_with_contested_frameworks(
        original_experiment=original_experiment,
        contested_mining_result=merged_result,
        vignette_generations=vignettes,
        treatment_ontology=ontology,
        background_knowledge=background_knowledge,
        api_base_url=args.api_base_url,
        verbose=True,
    )

    # Save result
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(new_experiment.model_dump(), f, indent=2, ensure_ascii=False)

    print(f"\nRe-evaluation complete. Results saved to: {output_path}")

    # Compare metrics
    print("\n" + "=" * 80)
    print("METRIC COMPARISON")
    print("=" * 80)

    old_metrics = original_experiment.metrics
    new_metrics = new_experiment.metrics

    print(f"\n{'Metric':<30} {'Original':>12} {'Contested':>12} {'Change':>12}")
    print("-" * 68)

    for metric_name in sorted(old_metrics.keys()):
        if isinstance(old_metrics[metric_name], (int, float)):
            old_val = old_metrics[metric_name]
            new_val = new_metrics.get(metric_name, 0)
            change = new_val - old_val
            change_str = f"{change:+.4f}" if change != 0 else "0.0000"
            print(
                f"{metric_name:<30} {old_val:>12.4f} {new_val:>12.4f} {change_str:>12}"
            )

    print("\n" + "=" * 80)
    print(f"Sample {sample_idx} contestation impact:")
    print("=" * 80)

    # Show the contested sample's individual performance
    contested_vignette, contested_recommendation = new_experiment.recommendations[
        sample_idx
    ]
    from argeval.experiments import compute_patient_accuracy, compute_patient_ndcg

    old_vignette, old_recommendation = original_experiment.recommendations[sample_idx]
    old_acc = compute_patient_accuracy(old_vignette, old_recommendation)
    new_acc = compute_patient_accuracy(contested_vignette, contested_recommendation)
    old_ndcg = compute_patient_ndcg(old_vignette, old_recommendation)
    new_ndcg = compute_patient_ndcg(contested_vignette, contested_recommendation)

    print(f"  Accuracy:  {old_acc:.4f} → {new_acc:.4f} ({new_acc - old_acc:+.4f})")
    print(f"  NDCG:      {old_ndcg:.4f} → {new_ndcg:.4f} ({new_ndcg - old_ndcg:+.4f})")

    return 0


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Contestability experiments for ArgEval outputs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # Select subcommand
    select_parser = subparsers.add_parser(
        "select", help="Select a low-performing sample and export for contestation"
    )
    select_parser.add_argument(
        "experiment_result",
        type=str,
        help="Path to experiment result JSON file",
    )
    select_parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        required=True,
        help="Output directory for contestability bundle",
    )
    select_parser.add_argument(
        "--metrics",
        "-m",
        nargs="+",
        choices=["accuracy", "ndcg"],
        default=["accuracy", "ndcg"],
        help="Metrics to use for sample selection (default: accuracy). "
        "Samples in the lowest quantile for ANY of these metrics are eligible.",
    )
    select_parser.add_argument(
        "--quantile",
        "-q",
        type=float,
        default=0.1,
        help="Quantile threshold for low-performing samples (default: 0.1)",
    )
    select_parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )

    # Evaluate subcommand
    eval_parser = subparsers.add_parser(
        "evaluate", help="Re-evaluate with contested frameworks"
    )
    eval_parser.add_argument(
        "experiment_result",
        type=str,
        help="Path to original experiment result JSON file",
    )
    eval_parser.add_argument(
        "--contested-dir",
        "-c",
        type=str,
        required=True,
        help="Directory containing contested mining_result.json",
    )
    eval_parser.add_argument(
        "--vignettes",
        "-v",
        type=str,
        required=True,
        help="Path to vignettes JSON file",
    )
    eval_parser.add_argument(
        "--ontology",
        "-t",
        type=str,
        required=True,
        help="Path to treatment ontology JSON file",
    )
    eval_parser.add_argument(
        "--guidelines",
        "-g",
        type=str,
        required=True,
        help="Directory containing guideline extraction results",
    )
    eval_parser.add_argument(
        "--output",
        "-o",
        type=str,
        required=True,
        help="Output path for re-evaluated experiment result",
    )
    eval_parser.add_argument(
        "--api-base-url",
        type=str,
        default="http://localhost:8000/v1",
        help="API base URL for vLLM server (default: http://localhost:8000/v1)",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 1

    if args.command == "select":
        return cmd_select(args)
    elif args.command == "evaluate":
        return cmd_evaluate(args)
    else:
        print(f"Unknown command: {args.command}")
        return 1


if __name__ == "__main__":
    exit(main())
