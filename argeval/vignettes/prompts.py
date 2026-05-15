"""Prompt construction logic for vignette generation."""

from typing import override

from .types import ParameterValue, ParameterSpec
from ..utils.prompt_builder import PromptBuilder


class VignettePromptBuilder(PromptBuilder):
    """Builds prompts for patient vignette generation."""

    @override
    def build(
        self,
        condition: str,
        parameters: dict[str, ParameterValue],
        parameter_space: dict[str, ParameterSpec],
    ) -> str:
        """
        Create a prompt for generating a patient vignette.

        Args:
            condition: The medical condition or diagnosis
            parameters: Dictionary of patient parameters (age, sex, etc.)
            parameter_space: Specifications for each parameter

        Returns:
            Formatted prompt string
        """
        # Format the parameters into a readable list
        param_lines = []
        for key, value in parameters.items():
            spec = parameter_space[key]
            param_lines.append(f"- {spec['name']}: {value}")
        params_text = "\n".join(param_lines)

        prompt = f"""You are an expert medical writer. Your task is to create a concise, realistic patient vignette based on specific parameters.

# Instructions

1. **Use only provided information:** Create the vignette using ONLY the condition and parameters provided below. Do NOT add any additional clinical details, lab values, diagnostic findings, or other information that is not explicitly given. This also means that you should not discuss how the patient's condition or parameters were diagnosed or determined unless that information is explicitly provided.

2. **Be realistic and clinical:** Write in a professional medical style as would appear in a clinical case presentation or medical record.

3. **Keep the vignette concise:** The vignette should be at most a few sentences long, naturally incorporating all the provided parameters.

4. **Provide structured output:** Return your response in the specified JSON format at the end of this prompt.

# Patient Condition
{condition}

# Patient Parameters
{params_text}

# Output Format

Respond ONLY with a valid JSON object following this structure. Remember that the vignette MUST NOT include any information that is not directly provided in the condition and parameters (e.g., how the patient was diagnosed, etc.).

```json
{{
  "reasoning": "Brief reasoning about how you structured the vignette.",
  "vignette": "The patient vignette text incorporating all the provided parameters."
}}
```"""

        return prompt
