"""LLM-based baseline for treatment recommendation."""

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential
from typing import override

from .recommender import RecommenderModel

from .prompts import LlmPromptBuilder
from .types import (
    BackgroundKnowledge,
    TextualRecommendationResult,
    TreatmentRecommendationOutput,
)
from argeval.ontology import TreatmentOntology
from argeval.utils import (
    ReasoningEffort,
    TokenUsage,
    call_llm,
    parse_llm_json_response,
)


class LlmRecommenderBaseline(RecommenderModel[TextualRecommendationResult]):
    """LLM-based baseline for providing treatment recommendations.

    This model iterates over treatments in the ontology, uses background
    knowledge to evaluate each treatment's suitability for a patient, and
    outputs recommendations with textual explanations and confidence scores.
    """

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
        Initialize the LLM-based recommender baseline.

        Args:
            model_id: Model ID to use for recommendations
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
        self.prompt_builder = LlmPromptBuilder()

    @override
    def recommend_treatments(
        self,
        patient_information: str,
        treatment_ontology: TreatmentOntology,
        background_knowledge: BackgroundKnowledge,
        verbose: bool = False,
    ) -> TextualRecommendationResult:
        """Generate treatment recommendations based on patient data.

        Args:
            patient_information: A string containing relevant patient information
                (e.g., symptoms, diagnosis, medical history).
            treatment_ontology: An ontology containing available treatments and
                their relationships.
            background_knowledge: A background knowledge object containing
                extracted information from the relevant sources.
            verbose: Whether to print progress information.

        Returns:
            A TextualRecommendationResult containing treatment recommendations,
            scores, and explanations for all evaluated treatments.
        """
        if verbose:
            print(f"\n{'=' * 80}")
            print("LLM baseline treatment recommendation")
            print(f"{'=' * 80}")
            print(f"Evaluating {len(treatment_ontology.treatments)} treatment(s)")

        token_usage = TokenUsage()
        treatments = {}
        treatment_scores = {}
        explanations = {}
        source_references = {}

        # Iterate over all treatments in the ontology
        for i, treatment_with_refs in enumerate(treatment_ontology.treatments, start=1):
            if verbose:
                print(f"\n{'-' * 80}")
                print(
                    f"Evaluating treatment {i}/{len(treatment_ontology.treatments)}: {treatment_with_refs.treatment.name}"
                )
                print(f"{'-' * 80}")

            # Retrieve relevant background knowledge for this treatment
            relevant_knowledge = background_knowledge.retrieve_treatment_knowledge(
                treatment_with_refs.treatment.id, treatment_ontology
            )

            # Build prompt for this treatment
            prompt = self.prompt_builder.build(
                treatment=treatment_with_refs.treatment.name,
                patient_information=patient_information,
                background_knowledge=relevant_knowledge,
            )

            # Get LLM recommendation with retry logic
            response, usage = self._call_llm_with_retry(prompt)
            token_usage += usage

            # Store results
            treatments[treatment_with_refs.treatment.id] = treatment_with_refs
            treatment_scores[treatment_with_refs.treatment.id] = (
                response.recommendation_score
            )
            explanations[treatment_with_refs.treatment.id] = response.explanation
            source_references[treatment_with_refs.treatment.id] = response.references

            if verbose:
                print(f"Score: {response.recommendation_score:.2f}")
                print(f"Explanation: {response.explanation}")
                if response.references:
                    print(f"References: {len(response.references)} citation(s)")

        if verbose:
            print(f"\n{'=' * 80}")
            print(f"✓ Successfully evaluated {len(treatments)} treatment(s)")
            print(f"{'=' * 80}\n")

        return TextualRecommendationResult(
            model_type="llm-baseline",
            model_id=self.model_id,
            treatments=treatments,
            treatment_scores=treatment_scores,
            explanations=explanations,
            source_references=source_references,
            token_usage=token_usage,
        )

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _call_llm_with_retry(
        self, prompt: str, verbose: bool = False
    ) -> tuple[TreatmentRecommendationOutput, TokenUsage]:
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

        return parse_llm_json_response(
            response_text, TreatmentRecommendationOutput
        ), token_usage
