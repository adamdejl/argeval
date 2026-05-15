"""Shared utilities for LLM interactions and response parsing."""

from typing import Any, Literal, TypeVar, cast

import json_repair
from openai import OpenAI
from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)

type ReasoningEffort = Literal["low", "medium", "high"] | None


class TokenUsage(BaseModel):
    """Token usage information from LLM API calls.

    Attributes:
        prompt_tokens: Number of tokens in the input prompt
        completion_tokens: Number of tokens in the completion (excluding reasoning)
        reasoning_tokens: Number of tokens used for reasoning (for reasoning models)
        total_tokens: Total number of tokens used
    """

    prompt_tokens: int = Field(default=0, description="Input tokens")
    completion_tokens: int = Field(default=0, description="Completion tokens")
    total_tokens: int = Field(default=0, description="Total tokens")

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        """Add two TokenUsage objects together."""
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


def call_llm(
    client: OpenAI,
    model_id: str,
    prompt: str,
    max_tokens: int,
    temperature: float | None = None,
    reasoning_effort: ReasoningEffort = None,
    seed: int = 42,
    verbose: bool = False,
) -> tuple[str, TokenUsage]:
    """
    Call an LLM with the given parameters and return the response text and token usage.

    Args:
        client: The API client for making LLM requests
        model_id: The model identifier to use
        prompt: The prompt text to send to the LLM
        max_tokens: Maximum number of tokens in the response
        temperature: Sampling temperature (None to use model default)
        reasoning_effort: Optional reasoning effort parameter for supported models
        seed: Random seed for reproducibility
        verbose: Whether to print reasoning output if available

    Returns:
        Tuple of (response text, token usage information)

    Raises:
        ValueError: If the LLM returns an empty response
    """
    # Prepare API call parameters
    api_params = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "seed": seed,
    }

    # Add temperature if set
    if temperature is not None:
        api_params["temperature"] = temperature

    # Add reasoning_effort only if supported (some models may not support it)
    if reasoning_effort:
        api_params["reasoning_effort"] = reasoning_effort

    response = client.chat.completions.create(**api_params, timeout=300)
    response_text = response.choices[0].message.content

    if verbose:
        if (
            hasattr(response.choices[0].message, "reasoning")
            and response.choices[0].message.reasoning
        ):
            print("—————[ LLM Reasoning ]—————")
            print(response.choices[0].message.reasoning)

    if not response_text:
        raise ValueError("Received empty response from LLM")

    # Extract token usage information
    token_usage = TokenUsage()
    if hasattr(response, "usage") and response.usage:
        token_usage.prompt_tokens = getattr(response.usage, "prompt_tokens", 0)
        token_usage.completion_tokens = getattr(response.usage, "completion_tokens", 0)
        token_usage.total_tokens = getattr(response.usage, "total_tokens", 0)

    return response_text, token_usage


def normalize_hyphens(text: str) -> str:
    """
    Normalize various hyphen-like Unicode characters to a standard ASCII hyphen.

    Args:
        text: The input text to normalize

    Returns:
        The normalized text with hyphens replaced
    """
    replacements = {
        "\u2010": "-",  # Hyphen
        "\u2011": "-",  # Non-breaking hyphen
        "\u2012": "-",  # Figure dash
        "\u2013": "-",  # En dash
        "\u2212": "-",  # Minus sign
        "\ufe63": "-",  # Small hyphen-minus
    }

    # Create a translation table
    table = str.maketrans(replacements)

    return text.translate(table)


def parse_llm_json_response(response_text: str, model_class: type[T]) -> T:
    """
    Parse and validate a structured JSON response from an LLM using Pydantic.

    This function handles JSON responses that may be wrapped in markdown code blocks
    or provided as plain JSON text.

    Args:
        response_text: The raw response text from the LLM
        model_class: The Pydantic model class to use for validation

    Returns:
        Validated instance of the model class

    Raises:
        ValueError: If parsing or validation fails
    """
    try:
        # Normalize hyphens
        response_text = normalize_hyphens(response_text)

        # Look for JSON content between ```json and ```
        if "```json" in response_text:
            json_start = response_text.find("```json") + 7
            json_end = response_text.find("```", json_start)
            json_text = response_text[json_start:json_end].strip()
        else:
            # Try to parse the whole response as JSON
            json_text = response_text.strip()

        # Parse JSON and validate with Pydantic
        json_data = cast(dict[str, Any], json_repair.loads(json_text))
        return model_class(**json_data)
    except Exception as e:
        print(f"WARNING: Unable to parse LLM response as {model_class.__name__}:")
        print(response_text)
        raise ValueError(f"Error parsing LLM response: {e}\nResponse: {response_text}")
