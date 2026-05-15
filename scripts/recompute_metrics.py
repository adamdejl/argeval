#!/usr/bin/env python3
"""Script to recompute metrics for existing experiment results.

This script loads an ExperimentResult JSON file, recomputes all metrics
(including any newly added ones), and writes the updated results back.

Usage:
    python scripts/recompute_metrics.py <result_file.json> [--output <output_file.json>] [--verbose]
"""

import argparse
import json
from pathlib import Path

from argeval.experiments import ExperimentResult, compute_all_metrics


def load_experiment_result(result_path: Path) -> ExperimentResult:
    """Load experiment result from JSON file.

    Args:
        result_path: Path to the experiment result JSON file.

    Returns:
        Experiment result object.
    """
    with open(result_path, "r") as f:
        data = json.load(f)
    return ExperimentResult(**data)


def recompute_metrics_for_file(
    result_path: Path,
    output_path: Path | None = None,
    verbose: bool = False,
    metric_names: list[str] | None = None,
) -> ExperimentResult:
    """Recompute metrics for an experiment result file.

    Args:
        result_path: Path to the experiment result JSON file.
        output_path: Path to save updated result. If None, overwrites input file.
        verbose: Whether to print verbose output during metric computation.
        metric_names: Optional list of specific metrics to compute. If None, computes all.

    Returns:
        The updated ExperimentResult object.
    """
    print(f"Loading experiment result from: {result_path}")
    experiment_result = load_experiment_result(result_path)
    recommendations = experiment_result.recommendations

    if metric_names:
        print(f"Computing selected metrics: {', '.join(metric_names)}")
    else:
        print("Computing all metrics...")

    new_metrics = compute_all_metrics(
        recommendations=recommendations,  # type: ignore
        verbose=verbose,
        metric_names=metric_names,
    )

    # Update metrics in the experiment result
    old_metrics = experiment_result.metrics
    experiment_result.metrics = new_metrics

    # Display changes
    print("\n" + "=" * 60)
    print("METRIC COMPARISON")
    print("=" * 60)

    all_metric_keys = set(old_metrics.keys()) | set(new_metrics.keys())
    for key in sorted(all_metric_keys):
        old_val = old_metrics.get(key, "N/A")
        new_val = new_metrics.get(key, "N/A")

        # Format numeric values
        if isinstance(old_val, (int, float)):
            old_str = f"{old_val:.4f}"
        else:
            old_str = str(old_val)

        if isinstance(new_val, (int, float)):
            new_str = f"{new_val:.4f}"
        else:
            new_str = str(new_val)

        # Show if value changed
        change_marker = "" if old_str == new_str else " [CHANGED]"

        if isinstance(old_val, list) or isinstance(new_val, list):
            old_str = "list(...)"
            new_str = "list(...)"

        print(f"  {key}:")
        print(f"    Old: {old_str}")
        print(f"    New: {new_str}{change_marker}")

    # Save updated result
    if output_path is None:
        output_path = result_path

    print(f"\nSaving updated results to: {output_path}")
    with open(output_path, "w") as f:
        json.dump(experiment_result.model_dump(), f, indent=2, ensure_ascii=False)

    print("✓ Metrics recomputed successfully!")

    return experiment_result


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Recompute metrics for experiment result files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Recompute all metrics and overwrite the file
  python scripts/recompute_metrics.py outputs/experiments/my_experiment.json

  # Recompute and save to a new file
  python scripts/recompute_metrics.py outputs/experiments/my_experiment.json \\
      --output outputs/experiments/my_experiment_updated.json

  # Recompute specific metrics with verbose output
  python scripts/recompute_metrics.py outputs/experiments/my_experiment.json \\
      --metrics ndcg accuracy --verbose

  # Recompute metrics for multiple files
  for f in outputs/experiments/*.json; do
      python scripts/recompute_metrics.py "$f"
  done
        """,
    )
    parser.add_argument(
        "result_file",
        type=Path,
        help="Path to the experiment result JSON file",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output path for updated result (default: overwrite input file)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print verbose output during metric computation",
    )
    parser.add_argument(
        "--metrics",
        "-m",
        nargs="+",
        default=None,
        help="Specific metrics to compute (default: all metrics)",
    )

    args = parser.parse_args()

    if not args.result_file.exists():
        print(f"Error: File not found: {args.result_file}")
        return 1

    try:
        recompute_metrics_for_file(
            result_path=args.result_file,
            output_path=args.output,
            verbose=args.verbose,
            metric_names=args.metrics,
        )
        return 0
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
