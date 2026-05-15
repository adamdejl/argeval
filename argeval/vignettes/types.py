"""Data models for vignette generation."""

import json
from pathlib import Path
from typing import TypedDict

from pydantic import BaseModel, Field

from ..utils import TokenUsage

type ParameterValue = str | int | float


class ParameterSpec(TypedDict):
    """Specification for a single patient parameter."""

    name: str
    description: str
    possible_values: list[ParameterValue]


class VignetteOutput(BaseModel):
    """Pydantic model for a single vignette from LLM."""

    reasoning: str = Field(..., description="Reasoning about the vignette construction")
    vignette: str = Field(..., description="The generated patient vignette text")


class Vignette(BaseModel):
    """Result of a single vignette generation."""

    vignette: str
    parameters: dict[str, str | int | float]
    condition: str


class VignetteGenerations(BaseModel):
    """Result of complete vignette generation process."""

    vignettes: list[Vignette]
    token_usage: TokenUsage = Field(
        default_factory=TokenUsage,
        description="Token usage information from LLM calls during generation",
    )

    @property
    def total_vignettes(self) -> int:
        """Total number of vignettes generated."""
        return len(self.vignettes)

    def save_to_json(self, output_path: str | Path):
        """
        Save extraction result to a JSON file.

        Args:
            output_path: Path to save the JSON file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.model_dump(), f, indent=2, ensure_ascii=False)

    def print(self):
        """Print a summary of the vignette generation result."""
        # Display summary statistics
        print("=" * 80)
        print("VIGNETTE GENERATION SUMMARY")
        print("=" * 80)

        print(f"\nTotal vignettes: {self.total_vignettes}")

        if self.vignettes:
            # Display condition (assuming all vignettes have same condition)
            condition = self.vignettes[0].condition
            print(f"Condition: {condition}")

            # Get unique parameter names
            param_names = list(self.vignettes[0].parameters.keys())
            print(f"Parameters varied: {', '.join(param_names)}")

        # Display all vignettes
        print(f"\n{'=' * 80}")
        print("All vignettes")
        print("=" * 80)

        for i, result in enumerate(self.vignettes, 1):
            # Format parameters
            params_str = ", ".join(
                f"{key}={value}" for key, value in result.parameters.items()
            )
            title = f"Vignette {i} ({params_str})"
            print(f"\n—————[ {title} ]—————")
            print(result.vignette)
            print()
