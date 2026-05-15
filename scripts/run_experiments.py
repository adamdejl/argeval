#!/usr/bin/env python
"""Run main treatment recommendation experiments."""

import sys

sys.stdout.reconfigure(line_buffering=True)  # type: ignore

# ruff: disable[E402]
import argparse
import json
from pathlib import Path
from typing import Literal

from argeval.extraction import ExtractionResult
from argeval.models import BackgroundKnowledge
from argeval.ontology import TreatmentOntology
from argeval.vignettes import VignetteGenerations
from argeval.experiments import ExperimentConfig, ExperimentRunner, VllmConfig
# ruff: enable[E402]


def load_data(base_path: Path):
    """Load all required data for experiments.

    Args:
        base_path: Base path to the project directory.

    Returns:
        Tuple of (vignettes, treatment_ontology, background_knowledge).
    """
    print("Loading data...")

    # Load vignettes
    vignettes_path = base_path / "outputs/vignettes/gbm_vignettes.json"
    print(f"  Loading vignettes from: {vignettes_path}")
    with open(vignettes_path, "r", encoding="utf-8") as f:
        vignettes_data = json.load(f)
        vignettes = VignetteGenerations(**vignettes_data)
    print(f"  ✓ Loaded {vignettes.total_vignettes} vignettes")

    # Load treatment ontology
    ontology_path = base_path / "outputs/treatments/gbm_filtered_leaves.json"
    print(f"  Loading treatment ontology from: {ontology_path}")
    with open(ontology_path, "r", encoding="utf-8") as f:
        ontology_data = json.load(f)
        treatment_ontology = TreatmentOntology(**ontology_data)
    print(f"  ✓ Loaded {treatment_ontology.total_treatments} treatments")

    # Load guidelines (background knowledge)
    guideline_ids = ["ESMO", "NCCN-GBM", "NICE-GBM", "SNO-EANO-GBM"]
    extraction_results = []
    print("  Loading guidelines:")
    for guideline_id in guideline_ids:
        guideline_path = base_path / f"outputs/guidelines/{guideline_id}.json"
        print(f"    - {guideline_id} from: {guideline_path}")
        with open(guideline_path, "r", encoding="utf-8") as f:
            guideline_data = json.load(f)
            extraction_result = ExtractionResult(**guideline_data)
            extraction_results.append(extraction_result)

    background_knowledge = BackgroundKnowledge.from_extraction_results(
        extraction_results
    )
    print(f"  ✓ Loaded {len(extraction_results)} guidelines")

    print("✓ All data loaded successfully\n")

    return vignettes, treatment_ontology, background_knowledge


def create_experiment_configs(
    model_id: str,
    port: int,
    gpu_devices: list[int],
    experiment_types: list[Literal["llm-baseline", "argllm", "argeval"]],
    depths: list[int],
    estimate_root_base_score_options: list[bool],
    use_scheme_options: list[bool],
) -> list[ExperimentConfig]:
    """Create all experiment configurations.

    Args:
        model_id: ID of the model to use for experiments.
        port: Port for the vLLM server.
        gpu_devices: List of CUDA device IDs to use for vLLM.
        experiment_types: List of experiment types to run.
        depths: List of depth values for argumentation frameworks.
        estimate_root_base_score_options: List of estimate_root_base_score options.
        use_scheme_options: List of use_scheme options.

    Returns:
        List of experiment configurations.
    """
    vllm_config = VllmConfig(
        model_id=model_id,
        port=port,
        gpu_devices=gpu_devices,
        max_model_len=None,
        gpu_memory_utilization=0.9,
    )
    model_base_name = model_id.split("/")[-1]

    configs = []

    # Generate configs for each experiment type
    for exp_type in experiment_types:
        if exp_type == "llm-baseline":
            # LLM Baseline doesn't use depth, root score, or scheme options
            config_name = f"{model_base_name}-llm-baseline"
            configs.append(
                ExperimentConfig(
                    experiment_name=config_name,
                    model_type=exp_type,
                    vllm_config=vllm_config,
                )
            )
        else:
            # ArgLLM and ArgEval need combinations of depth, root score, and scheme options
            for depth in depths:
                for estimate_root in estimate_root_base_score_options:
                    for use_scheme in use_scheme_options:
                        # Create intuitive name
                        config_name = (
                            f"{model_base_name}-{exp_type}-"
                            f"d-{depth}-"
                            f"root-{str(estimate_root).lower()}-"
                            f"scheme-{str(use_scheme).lower()}"
                        )

                        configs.append(
                            ExperimentConfig(
                                experiment_name=config_name,
                                model_type=exp_type,
                                vllm_config=vllm_config,
                                semantics="dfquad",
                                conservativeness=1.0,
                                depth=depth,
                                estimate_root_base_score=estimate_root,
                                use_scheme=use_scheme,
                            )
                        )

    return configs


def parse_arguments():
    """Parse command-line arguments.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Run treatment recommendation experiments with configurable parameters.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all experiment types with default parameters
  python run_experiments.py --model-id openai/gpt-oss-20b
  
  # Run only ArgLLM experiments with specific depths
  python run_experiments.py --model-id openai/gpt-oss-20b \\
      --experiment-types argllm --depths 1 2
  
  # Run ArgLLM and ArgEval with different scheme options
  python run_experiments.py --model-id openai/gpt-oss-20b \\
      --experiment-types argllm argeval \\
      --use-scheme-options false true
        """,
    )

    parser.add_argument(
        "--model-id",
        type=str,
        default="openai/gpt-oss-20b",
        help="Model ID to use for experiments (default: openai/gpt-oss-20b)",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for vLLM server (default: 8000)",
    )

    parser.add_argument(
        "--gpu-devices",
        nargs="+",
        type=int,
        default=[2],
        help="List of CUDA device IDs to use for vLLM (default: [2])",
    )

    parser.add_argument(
        "--experiment-types",
        nargs="+",
        choices=["llm-baseline", "argllm", "argeval"],
        default=["llm-baseline", "argllm", "argeval"],
        help="List of experiment types to run (default: all types)",
    )

    parser.add_argument(
        "--depths",
        nargs="+",
        type=int,
        default=[1, 2],
        help="List of depth values for argumentation frameworks (default: [1, 2])",
    )

    parser.add_argument(
        "--estimate-root-base-score-options",
        nargs="+",
        type=lambda x: x.lower() == "true",
        default=[False, True],
        help="List of estimate_root_base_score options as 'true' or 'false' (default: [false, true])",
    )

    parser.add_argument(
        "--use-scheme-options",
        nargs="+",
        type=lambda x: x.lower() == "true",
        default=[False, True],
        help="List of use_scheme options as 'true' or 'false' (default: [false, true])",
    )

    return parser.parse_args()


def main():
    """Main function to run all experiments."""
    # Parse command-line arguments
    args = parse_arguments()

    # Configuration
    BASE_PATH = Path(__file__).parent.parent
    OUTPUT_DIR = BASE_PATH / "outputs/experiments"

    print("=" * 80)
    print("Treatment Recommendation Experiment Runner")
    print("=" * 80)
    print(f"Model: {args.model_id}")
    print(f"Port: {args.port}")
    print(f"Experiment types: {', '.join(args.experiment_types)}")
    print(f"Depths: {args.depths}")
    print(f"Estimate root base score options: {args.estimate_root_base_score_options}")
    print(f"Use scheme options: {args.use_scheme_options}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 80)
    print()

    try:
        # Load data
        vignettes, treatment_ontology, background_knowledge = load_data(BASE_PATH)

        # Create experiment configurations
        configs = create_experiment_configs(
            model_id=args.model_id,
            port=args.port,
            gpu_devices=args.gpu_devices,
            experiment_types=args.experiment_types,
            depths=args.depths,
            estimate_root_base_score_options=args.estimate_root_base_score_options,
            use_scheme_options=args.use_scheme_options,
        )
        print(f"Created {len(configs)} experiment configurations:")
        for i, config in enumerate(configs, 1):
            config_details = f"  {i}. {config.experiment_name} ({config.model_type})"
            if config.model_type != "llm-baseline":
                config_details += f" [depth={config.depth}, root={config.estimate_root_base_score}, scheme={config.use_scheme}]"
            print(config_details)
        print()

        # Create experiment runner
        runner = ExperimentRunner(
            vignette_generations=vignettes,
            treatment_ontology=treatment_ontology,
            background_knowledge=background_knowledge,
            output_dir=OUTPUT_DIR,
        )

        # Run all experiments
        results = runner.run_experiments(
            configs=configs,
            compute_metrics=True,
            save_results=True,
            manage_vllm=True,
        )

        # Print summary
        print("\n" + "=" * 80)
        print("EXPERIMENT SUMMARY")
        print("=" * 80)
        print(f"Total experiments: {len(configs)}")
        print(f"Successful: {len(results)}")
        print(f"Failed: {len(configs) - len(results)}")

        if results:
            print("\nResults:")
            for result in results:
                exp_name = result.config.experiment_name
                print(f"\n  {exp_name}:")
                print(f"    - Execution time: {result.execution_time:.2f}s")
                if "average_ndcg" in result.metrics:
                    print(f"    - Average NDCG: {result.metrics['average_ndcg']:.4f}")
                print(f"    - Total tokens: {result.token_usage.total_tokens:,}")

        print("\n" + "=" * 80)
        print("All experiments completed!")
        print("=" * 80)

    except KeyboardInterrupt:
        print("\n\nExperiment run interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nFatal error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
