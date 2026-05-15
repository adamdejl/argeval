#!/usr/bin/env python3
"""Script to display metrics from all experiment result files.

Usage:
    python scripts/aggregate_metrics.py [--directory <path>]
"""

import argparse
import json
from pathlib import Path

from argeval.experiments import ExperimentResult


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Display metrics from all experiment results."
    )
    parser.add_argument(
        "--directory",
        "-d",
        type=Path,
        default=Path("outputs/experiments"),
        help="Directory containing experiment result JSON files (default: outputs/experiments)",
    )

    args = parser.parse_args()

    if not args.directory.exists():
        print(f"Error: Directory not found: {args.directory}")
        return 1

    # Find all JSON files
    json_files = sorted(args.directory.glob("*.json"))

    if not json_files:
        print(f"No JSON files found in {args.directory}")
        return 0

    # Print metrics for each file
    for json_file in json_files:
        try:
            with open(json_file, "r") as f:
                data = json.load(f)
            experiment = ExperimentResult(**data)

            print(f"\n{json_file.name}")
            print("-" * 60)

            # Print token usage
            print("Token Usage:")
            print(f"  prompt_tokens: {experiment.token_usage.prompt_tokens:,}")
            print(f"  completion_tokens: {experiment.token_usage.completion_tokens:,}")
            print(f"  total_tokens: {experiment.token_usage.total_tokens:,}")
            print()

            # Print only numeric metrics
            print("Metrics:")
            for metric_name, metric_value in sorted(experiment.metrics.items()):
                if isinstance(metric_value, (int, float)):
                    print(f"  {metric_name}: {metric_value:.4f}")

        except Exception as e:
            print(f"\nError loading {json_file.name}: {e}")

    return 0


if __name__ == "__main__":
    exit(main())
