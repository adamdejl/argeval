"""ArgEval inference-time recommender component."""

import traceback
from typing import Any, override

from jsonschema import ValidationError
from jsonschema.validators import Draft202012Validator
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

from argeval.argumentation import (
    ArgumentationFramework,
    ArgumentationSemanticsName,
)
from argeval.ontology import TreatmentOntology, TreatmentWithReferences
from argeval.utils import (
    ReasoningEffort,
    TokenUsage,
    call_llm,
    parse_llm_json_response,
)

from ..prompts import ArgEvalExtractionPromptBuilder
from ..recommender import RecommenderModel
from ..types import (
    ArgEvalMiningResult,
    ArgEvalRecommendationResult,
    BackgroundKnowledge,
    PatientParameterExtractionOutput,
)


class ArgEvalRecommender(RecommenderModel[ArgEvalRecommendationResult]):
    """ArgEval recommender using pre-mined argumentation frameworks."""

    def __init__(
        self,
        *,
        mining_result: ArgEvalMiningResult,
        model_id: str,
        semantics: ArgumentationSemanticsName = "qe",
        conservativeness: float = 1.0,
        max_tokens: int = 4096,
        temperature: float | None = None,
        reasoning_effort: ReasoningEffort = "medium",
        api_base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
    ):
        """Initialize the ArgEval recommender.

        Args:
            mining_result: Pre-computed mining result containing general
                argumentation frameworks and the unified parameter schema.
            model_id: Model ID for patient parameter extraction.
            semantics: Argumentation semantics to use for evaluation.
            conservativeness: Conservativeness parameter for argumentation
                semantics.
            max_tokens: Maximum tokens per LLM response.
            temperature: Sampling temperature.
            reasoning_effort: Reasoning effort level (for supported models).
            api_base_url: Base URL for LLM API.
            api_key: API key for LLM service.
        """
        self.mining_result = mining_result
        self.client = OpenAI(base_url=api_base_url, api_key=api_key)
        self.model_id = model_id
        self.semantics: ArgumentationSemanticsName = semantics
        self.conservativeness = conservativeness
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.reasoning_effort: ReasoningEffort = reasoning_effort

        self.extraction_prompt_builder = ArgEvalExtractionPromptBuilder()

    @override
    def recommend_treatments(
        self,
        patient_information: str,
        treatment_ontology: TreatmentOntology,
        background_knowledge: BackgroundKnowledge,
        verbose: bool = False,
    ) -> ArgEvalRecommendationResult:
        """Generate treatment recommendations for a patient case.

        Extracts patient parameters from the free-text case description,
        instantiates pre-mined argumentation frameworks, and evaluates them.

        Args:
            patient_information: Free-text patient case description.
            treatment_ontology: Treatment ontology (used for result metadata
                and to determine which treatments to evaluate).
            background_knowledge: Not used at inference time (frameworks are
                pre-mined). Accepted for protocol compatibility with
                other recommender models.
            verbose: Whether to print progress information.

        Returns:
            ArgEvalRecommendationResult with recommendation scores
            and per-treatment instantiated argumentation frameworks.
        """
        if verbose:
            print(f"\n{'=' * 80}")
            print("ArgEval treatment recommendation")
            print(f"{'=' * 80}")
            print(f"Semantics: {self.semantics}")
            print(f"Conservativeness: {self.conservativeness}")
            n_frameworks = len(self.mining_result.treatment_frameworks)
            print(f"Available frameworks: {n_frameworks}")

        token_usage = TokenUsage()

        # Step 1: Extract patient parameters from the case description.
        if verbose:
            print("\nExtracting patient parameters...")

        patient_parameters, usage = self._extract_patient_parameters(
            patient_information=patient_information,
            verbose=verbose,
        )
        token_usage += usage

        if verbose:
            n_extracted = len(patient_parameters)
            print(
                f"Extracted {n_extracted} parameter(s): "
                f"{list(patient_parameters.keys())}"
            )

        # Step 2: Instantiate and evaluate frameworks for each treatment.
        treatments: dict[str, TreatmentWithReferences] = {}
        treatment_scores: dict[str, float] = {}
        explanations: dict[str, ArgumentationFramework] = {}
        frameworks = self.mining_result.treatment_frameworks

        for i, treatment_with_refs in enumerate(treatment_ontology.treatments, start=1):
            treatment_id = treatment_with_refs.treatment.id

            if treatment_id not in frameworks:
                if verbose:
                    print(
                        f"\n  Skipping "
                        f"{treatment_with_refs.treatment.name}: "
                        f"no pre-mined framework"
                    )
                continue

            if verbose:
                print(f"\n  Evaluating {treatment_with_refs.treatment.name}...")

            general_af = frameworks[treatment_id]

            # Instantiate case-specific AF according to the patient parameters.
            af = general_af.instantiate(patient_parameters)

            if verbose:
                total_args = len(general_af.arguments)
                active_args = len(af.arguments)
                print(f"    Active arguments: {active_args}/{total_args}")

            # Evaluate strengths using argumentation semantics.
            strengths = af.evaluate_strengths(
                semantics=self.semantics,
                conservativeness=self.conservativeness,
            )

            root_strength = strengths[af.root.id]

            treatments[treatment_id] = treatment_with_refs
            treatment_scores[treatment_id] = root_strength
            explanations[treatment_id] = af

            if verbose:
                print(f"    Score: {root_strength:.4f}")

        if verbose:
            print(f"\n{'=' * 80}")
            print(f"Evaluated {len(treatments)} treatment(s)")
            print(f"{'=' * 80}\n")

        return ArgEvalRecommendationResult(
            model_type="argeval",
            model_id=self.model_id,
            semantics=self.semantics,
            patient_parameters=patient_parameters,
            treatments=treatments,
            treatment_scores=treatment_scores,
            explanations=explanations,
            token_usage=token_usage,
        )

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _extract_patient_parameters(
        self,
        patient_information: str,
        verbose: bool = False,
    ) -> tuple[dict[str, Any], TokenUsage]:
        """Extract patient parameters from a case description using the LLM.

        Args:
            patient_information: Free-text patient case description.
            verbose: Whether to print progress.

        Returns:
            Tuple of (extracted parameters dict, token usage).

        Raises:
            ValueError: If extraction or validation fails (triggers retry
                via tenacity).
        """
        prompt = self.extraction_prompt_builder.build(
            patient_information=patient_information,
            schema=self.mining_result.patient_parameter_schema,
        )

        response_text, token_usage = call_llm(
            client=self.client,
            model_id=self.model_id,
            prompt=prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            reasoning_effort=self.reasoning_effort,
            verbose=False,
        )

        result = parse_llm_json_response(
            response_text, PatientParameterExtractionOutput
        )

        # Validate extracted parameters against the unified schema.
        self._validate_patient_parameters(result.parameters)

        return result.parameters, token_usage

    def _validate_patient_parameters(self, parameters: dict[str, Any]) -> None:
        """Validate extracted parameters against the patient parameter schema.

        Args:
            parameters: Extracted parameters to validate.

        Raises:
            ValueError: If the parameters violate the schema.
        """
        try:
            Draft202012Validator(self.mining_result.patient_parameter_schema).validate(
                parameters
            )
        except ValidationError as e:
            print("WARNING: Extracted patient parameters failed schema validation:")
            traceback.print_exc()
            raise ValueError(
                f"Extracted patient parameters failed schema validation: {e.message}"
            )
