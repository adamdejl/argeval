from typing import Protocol


class PromptBuilder(Protocol):
    """Protocol for prompt builders that construct LLM prompts."""

    def build(self, *args, **kwargs) -> str:
        """
        Build and return a prompt string.

        Args:
            *args: Positional arguments for prompt formatting
            **kwargs: Keyword arguments for prompt formatting

        Returns:
            Formatted prompt string
        """
        ...
