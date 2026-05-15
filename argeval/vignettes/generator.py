"""Vignette generation for creating patient case scenarios."""

import itertools

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

from .types import (
    ParameterValue,
    ParameterSpec,
    VignetteOutput,
    Vignette,
    VignetteGenerations,
)
from .prompts import VignettePromptBuilder
from ..utils import ReasoningEffort, TokenUsage, call_llm, parse_llm_json_response


class VignetteGenerator:
    """Generates patient vignettes based on parameter combinations."""

    def __init__(
        self,
        model_id: str,
        max_tokens: int = 16384,
        temperature: float | None = None,
        reasoning_effort: ReasoningEffort = "medium",
        api_base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
    ):
        """
        Initialize vignette generator.

        Args:
            model_id: Model ID to use for generation
            max_tokens: Maximum tokens in LLM response
            temperature: Sampling temperature
            reasoning_effort: Reasoning effort level (if supported by model)
            api_base_url: Base URL for LLM API
            api_key: API key for LLM service
        """
        self.client = OpenAI(
            base_url=api_base_url,
            api_key=api_key,
        )
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.reasoning_effort: ReasoningEffort = reasoning_effort
        self.prompt_builder = VignettePromptBuilder()

    def generate_vignettes(
        self,
        condition: str,
        parameter_space: dict[str, ParameterSpec],
        verbose: bool = False,
    ) -> VignetteGenerations:
        """
        Generate vignettes for all parameter combinations.

        Args:
            condition: The medical condition description
            parameter_space: Dictionary mapping parameter names to their specs.
                Each spec should have 'name', 'description', and 'values' keys.
            verbose: Whether to print progress information

        Returns:
            VignetteGenerations with all generated vignettes and metadata
        """
        self.token_usage = TokenUsage()

        # Extract parameter names and their possible values
        param_names = list(parameter_space.keys())
        param_values = [
            parameter_space[name]["possible_values"] for name in param_names
        ]

        # Generate all combinations
        combinations = list(itertools.product(*param_values))
        total_combinations = len(combinations)

        if verbose:
            print(f"Generating {total_combinations} vignettes...")

        results: list[Vignette] = []

        for i, combo in enumerate(combinations, 1):
            # Create parameter dictionary for this combination
            params = {name: value for name, value in zip(param_names, combo)}

            if verbose:
                print(f"\n[{i}/{total_combinations}] Generating vignette for: {params}")

            # Generate vignette
            vignette_text = self._generate_single_vignette(
                condition=condition,
                parameters=params,
                parameter_space=parameter_space,
                verbose=verbose,
            )

            # Store result
            result = Vignette(
                vignette=vignette_text,
                parameters=params,
                condition=condition,
            )
            results.append(result)

            if verbose:
                print(f"Generated: {vignette_text}")

        if verbose:
            print(f"\n✓ Successfully generated {len(results)} vignettes")

        return VignetteGenerations(vignettes=results, token_usage=self.token_usage)

    def _generate_single_vignette(
        self,
        condition: str,
        parameters: dict[str, ParameterValue],
        parameter_space: dict[str, ParameterSpec],
        verbose: bool = False,
    ) -> str:
        """
        Generate a single vignette for given parameters.

        Args:
            condition: The medical condition
            parameters: Dictionary of parameter values
            parameter_space: Specifications for each parameter
            verbose: Whether to print LLM reasoning

        Returns:
            Generated vignette text
        """
        # Build prompt
        prompt = self.prompt_builder.build(condition, parameters, parameter_space)

        # Call LLM with retry logic
        parsed_response, usage = self._call_llm_with_retry(prompt)
        self.token_usage += usage

        return parsed_response.vignette

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _call_llm_with_retry(
        self, prompt: str, verbose: bool = False
    ) -> tuple[VignetteOutput, TokenUsage]:
        """
        Call LLM API with retry logic.

        Args:
            prompt: The prompt to send to the LLM
            verbose: Whether to print LLM reasoning

        Returns:
            Tuple of (parsed LLM response, token usage)

        Raises:
            Exception: If all retry attempts fail
        """
        response_text, token_usage = call_llm(
            client=self.client,
            model_id=self.model_id,
            prompt=prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            reasoning_effort=self.reasoning_effort,
            verbose=verbose,
        )

        return parse_llm_json_response(response_text, VignetteOutput), token_usage
