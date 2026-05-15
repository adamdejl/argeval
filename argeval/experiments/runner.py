"""Experiment runner for systematic evaluation of treatment recommendation models."""

import json
import os
import subprocess
import time
from pathlib import Path
import traceback
from typing import Annotated, cast, Any, Literal
import unicodedata

import regex
import requests
from pydantic import BaseModel, Discriminator, Field

from argeval.argumentation import ArgumentationSemanticsName
from argeval.models import (
    ArgEvalMiner,
    ArgEvalMiningResult,
    ArgEvalRecommender,
    BackgroundKnowledge,
    ArgLlmRecommender,
    LlmRecommenderBaseline,
    TextualRecommendationResult,
    ArgumentativeRecommendationResult,
    ArgEvalRecommendationResult,
)
from argeval.ontology import TreatmentOntology
from argeval.utils import ReasoningEffort, TokenUsage
from argeval.vignettes import Vignette, VignetteGenerations
from .metrics import compute_all_metrics


def to_safe_filename(name: str) -> str:
    """Converts a string to a safe filename.

    Args:
        name (str): The string to convert.

    Returns:
        (str): The safe filename.
    """
    name = unicodedata.normalize("NFKD", name)
    name = regex.sub(r"[^\w\s-_]", "_", name)
    name = regex.sub(r"[\s]+", "_", name)
    return name


class VllmConfig(BaseModel):
    """Configuration for vLLM server."""

    model_id: str
    port: int = 8000
    gpu_devices: list[int] | None = None
    max_model_len: int | None = None
    gpu_memory_utilization: float = 0.9
    additional_args: list[str] = Field(default_factory=list)

    def model_post_init(self, __context):
        """Apply model-specific configuration overrides."""
        if self.model_id == "openai/gpt-oss-20b":
            if self.max_model_len is None:
                self.max_model_len = 65536

        if self.model_id == "Qwen/Qwen3-30B-A3B-FP8":
            # Only add if not already present
            if "--reasoning-parser" not in self.additional_args:
                self.additional_args.extend(["--reasoning-parser", "deepseek_r1"])

    @property
    def api_base_url(self) -> str:
        """Get the API base URL for this vLLM instance."""
        return f"http://localhost:{self.port}/v1"


class ExperimentConfig(BaseModel):
    """Configuration for a single experiment."""

    # Experiment identification
    experiment_name: str
    model_type: Literal["llm-baseline", "argllm", "argeval"]

    # Model configuration
    vllm_config: VllmConfig

    # Common parameters
    max_tokens: int = 16384
    temperature: float = 1.0
    reasoning_effort: ReasoningEffort = "medium"

    # Argumentative model parameters (argllm and argeval)
    semantics: ArgumentationSemanticsName = "dfquad"
    conservativeness: float = 1.0
    depth: int = 2
    estimate_root_base_score: bool = True
    use_scheme: bool = False

    # Execution parameters
    max_workers: int = 32
    verbose: bool = True


class ExperimentResult(BaseModel):
    """Results from a single experiment."""

    config: ExperimentConfig
    recommendations: list[
        tuple[
            Vignette,
            Annotated[
                TextualRecommendationResult
                | ArgumentativeRecommendationResult
                | ArgEvalRecommendationResult,
                Discriminator("result_type"),
            ],
        ]
    ]
    metrics: dict[str, Any]
    token_usage: TokenUsage
    mining_result: ArgEvalMiningResult | None = None
    execution_time: float = 0.0


class ExperimentRunner:
    """Runner for systematic experiments on treatment recommendation models."""

    def __init__(
        self,
        vignette_generations: VignetteGenerations,
        treatment_ontology: TreatmentOntology,
        background_knowledge: BackgroundKnowledge,
        output_dir: str | Path,
    ):
        """Initialize the experiment runner.

        Args:
            vignette_generations: Dataset of patient vignettes to evaluate on.
            treatment_ontology: Treatment ontology containing available treatments.
            background_knowledge: Extracted guideline information.
            output_dir: Directory to save experiment results.
        """
        self.vignette_generations = vignette_generations
        self.treatment_ontology = treatment_ontology
        self.background_knowledge = background_knowledge
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._vllm_process: subprocess.Popen | None = None
        self._current_vllm_config: VllmConfig | None = None

    def run_experiments(
        self,
        configs: list[ExperimentConfig],
        compute_metrics: bool = True,
        save_results: bool = True,
        manage_vllm: bool = True,
    ) -> list[ExperimentResult]:
        """Run multiple experiments sequentially.

        Args:
            configs: List of experiment configurations to run.
            compute_metrics: Whether to compute evaluation metrics.
            save_results: Whether to save results to disk.
            manage_vllm: Whether to automatically start/stop vLLM server.
                If False, assumes vLLM server is already running.

        Returns:
            List of experiment results.
        """
        results: list[ExperimentResult] = []

        print(f"\n{'=' * 80}")
        print(f"Running {len(configs)} experiment(s)")
        print(f"Output directory: {self.output_dir}")
        print(f"{'=' * 80}\n")

        for i, config in enumerate(configs, start=1):
            print(f"\n{'=' * 80}")
            print(f"Experiment {i}/{len(configs)}: {config.experiment_name}")
            print(f"Model type: {config.model_type}")
            print(f"Model ID: {config.vllm_config.model_id}")
            print(f"{'=' * 80}\n")

            try:
                # Restart vLLM if needed (different model or config)
                if manage_vllm:
                    if self._should_restart_vllm(config.vllm_config):
                        if self._vllm_process is not None:
                            print("Stopping previous vLLM instance...")
                            self.stop_vllm()

                        print("Starting vLLM instance...")
                        self.start_vllm(config.vllm_config)

                # Run the experiment
                result = self._run_single_experiment(
                    config, compute_metrics=compute_metrics
                )
                results.append(result)

                # Save results
                if save_results:
                    self._save_result(result)

                print(f"\n✓ Experiment {i} completed successfully")
                if compute_metrics and "average_ndcg" in result.metrics:
                    print(f"  Average NDCG: {result.metrics['average_ndcg']:.4f}")
                if compute_metrics and "average_accuracy" in result.metrics:
                    print(
                        f"  Average Accuracy: {result.metrics['average_accuracy']:.4f}"
                    )

            except Exception as e:
                print(f"\n✗ Experiment {i} failed with error: {e}")
                traceback.print_exc()
                self.stop_vllm()
                continue
            except KeyboardInterrupt:
                self.stop_vllm()
                raise

        # Cleanup
        if manage_vllm and self._vllm_process is not None:
            print("\nStopping vLLM instance...")
            self.stop_vllm()

        print(f"\n{'=' * 80}")
        print(f"Completed {len(results)}/{len(configs)} experiment(s)")
        print(f"{'=' * 80}\n")

        return results

    def _run_single_experiment(
        self,
        config: ExperimentConfig,
        compute_metrics: bool = True,
    ) -> ExperimentResult:
        """Run a single experiment.

        Args:
            config: Experiment configuration.
            compute_metrics: Whether to compute evaluation metrics.

        Returns:
            Experiment result.
        """
        start_time = time.time()

        # Create the appropriate recommender model
        if config.model_type == "llm-baseline":
            recommender = self._create_llm_baseline(config)
            mining_result = None
        elif config.model_type == "argllm":
            recommender = self._create_argllm(config)
            mining_result = None
        elif config.model_type == "argeval":
            # ArgEval requires mining first
            mining_result = self._mine_argeval_frameworks(config)
            recommender = self._create_argeval_recommender(config, mining_result)
        else:
            raise ValueError(f"Unknown model_type: {config.model_type}")

        # Run inference on all vignettes
        recommendations = recommender.recommend_treatments_for_generations(
            vignette_generations=self.vignette_generations,
            treatment_ontology=self.treatment_ontology,
            background_knowledge=self.background_knowledge,
            verbose=config.verbose,
            max_workers=config.max_workers,
        )
        recommendations = cast(list[tuple[Vignette, Any]], recommendations)

        # Compute metrics
        metrics = {}
        if compute_metrics:
            metrics = compute_all_metrics(
                recommendations=recommendations,  # type: ignore
                verbose=config.verbose,
            )

        # Aggregate token usage
        total_usage = TokenUsage()
        if mining_result is not None:
            total_usage += mining_result.token_usage
        for _, result in recommendations:
            total_usage += result.token_usage

        execution_time = time.time() - start_time

        return ExperimentResult(
            config=config,
            recommendations=recommendations,
            metrics=metrics,
            token_usage=total_usage,
            mining_result=mining_result,
            execution_time=execution_time,
        )

    def _create_llm_baseline(self, config: ExperimentConfig) -> LlmRecommenderBaseline:
        """Create LLM baseline recommender from config."""
        return LlmRecommenderBaseline(
            model_id=config.vllm_config.model_id,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            reasoning_effort=config.reasoning_effort,
            api_base_url=config.vllm_config.api_base_url,
            api_key="EMPTY",
        )

    def _create_argllm(self, config: ExperimentConfig) -> ArgLlmRecommender:
        """Create ArgLLM recommender from config."""
        return ArgLlmRecommender(
            model_id=config.vllm_config.model_id,
            semantics=config.semantics,
            conservativeness=config.conservativeness,
            depth=config.depth,
            estimate_root_base_score=config.estimate_root_base_score,
            use_scheme=config.use_scheme,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            reasoning_effort=config.reasoning_effort,
            api_base_url=config.vllm_config.api_base_url,
            api_key="EMPTY",
        )

    def _mine_argeval_frameworks(self, config: ExperimentConfig) -> ArgEvalMiningResult:
        """Mine general argumentation frameworks for ArgEval."""
        miner = ArgEvalMiner(
            model_id=config.vllm_config.model_id,
            depth=config.depth,
            estimate_root_base_score=config.estimate_root_base_score,
            use_scheme=config.use_scheme,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            reasoning_effort=config.reasoning_effort,
            api_base_url=config.vllm_config.api_base_url,
            api_key="EMPTY",
        )

        return miner.mine(
            treatment_ontology=self.treatment_ontology,
            background_knowledge=self.background_knowledge,
            verbose=config.verbose,
        )

    def _create_argeval_recommender(
        self, config: ExperimentConfig, mining_result: ArgEvalMiningResult
    ) -> ArgEvalRecommender:
        """Create ArgEval recommender from config and mining result."""
        return ArgEvalRecommender(
            mining_result=mining_result,
            model_id=config.vllm_config.model_id,
            semantics=config.semantics,
            conservativeness=config.conservativeness,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            reasoning_effort=config.reasoning_effort,
            api_base_url=config.vllm_config.api_base_url,
            api_key="EMPTY",
        )

    def start_vllm(self, config: VllmConfig, timeout: int = 600) -> None:
        """Start a vLLM server instance.

        Args:
            config: vLLM configuration.
            timeout: Maximum time in seconds to wait for vLLM to be ready.

        Raises:
            RuntimeError: If vLLM fails to start within the timeout period.
        """
        cmd = [
            "vllm",
            "serve",
            "--model",
            config.model_id,
            "--host",
            "127.0.0.1",
            "--port",
            str(config.port),
            "--gpu-memory-utilization",
            str(config.gpu_memory_utilization),
            "--load-format",
            "safetensors",
        ]

        env = {
            "PATH": os.environ.get("PATH", ""),
            "HF_HOME": os.environ.get("HF_HOME", ""),
        }

        # Add GPU device specification if provided
        if config.gpu_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, config.gpu_devices))

        # Add max model length if specified
        if config.max_model_len is not None:
            cmd.extend(["--max-model-len", str(config.max_model_len)])

        # Add any additional arguments
        cmd.extend(config.additional_args)

        print(f"Starting vLLM with command: {' '.join(cmd)}")
        if env:
            print(f"Environment: {env}")

        # Start the vLLM process
        self._vllm_process = subprocess.Popen(
            cmd,
            env=env,
            # TODO: Consider redirecting to log files instead
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
        )
        self._current_vllm_config = config

        # Wait for vLLM to be ready
        print("Waiting for vLLM to be ready...", end="", flush=True)
        start_time = time.time()
        health_url = f"http://127.0.0.1:{config.port}/health"
        while time.time() - start_time < timeout:
            try:
                response = requests.get(health_url, timeout=5)
                if response.status_code == 200:
                    print(" Ready!")
                    return
            except requests.exceptions.RequestException:
                pass

            # Check if process has terminated
            if self._vllm_process.poll() is not None:
                stdout, stderr = self._vllm_process.communicate()
                raise RuntimeError(
                    f"vLLM process terminated unexpectedly.\n"
                    f"stdout: {stdout}\nstderr: {stderr}"
                )

            print(".", end="", flush=True)
            time.sleep(5)

        # Timeout reached
        self.stop_vllm()
        raise RuntimeError(f"vLLM failed to start within {timeout} seconds")

    def stop_vllm(self) -> None:
        """Stop the running vLLM instance."""
        if self._vllm_process is not None:
            self._vllm_process.terminate()
            try:
                self._vllm_process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self._vllm_process.kill()
                self._vllm_process.wait()

            self._vllm_process = None
            self._current_vllm_config = None
            print("vLLM instance stopped.")

    def _should_restart_vllm(self, config: VllmConfig) -> bool:
        """Check if vLLM needs to be restarted for a new config."""
        if self._vllm_process is None:
            return True

        if self._current_vllm_config is None:
            return True

        # Compare key configuration parameters
        current = self._current_vllm_config
        return (
            current.model_id != config.model_id
            or current.gpu_devices != config.gpu_devices
            or current.max_model_len != config.max_model_len
            or current.gpu_memory_utilization != config.gpu_memory_utilization
        )

    def _save_result(self, result: ExperimentResult) -> None:
        """Save experiment result to disk.

        Args:
            result: Experiment result to save.
        """
        # Create experiment-specific directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Save complete result as a single JSON file
        result_path = (
            self.output_dir / f"{to_safe_filename(result.config.experiment_name)}.json"
        )
        with open(result_path, "w") as f:
            json.dump(result.model_dump(), f, indent=2, ensure_ascii=False)

        print(f"Results saved to: {result_path}")
