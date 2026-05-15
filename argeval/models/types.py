import copy
import json
from pathlib import Path
from typing import Any, Literal
from jsonschema import ValidationError
from jsonschema.validators import Draft202012Validator
from pydantic import BaseModel, Field

from argeval.argumentation import (
    Argument,
    ArgumentSource,
    ArgumentationFramework,
    Relation,
)
from argeval.argumentation.framework import (
    ArgumentationSemanticsName,
    SUPPORTED_SEMANTICS,
)
from argeval.extraction import Chunk, ExtractionMetadata, ExtractionResult
from argeval.ontology import TreatmentOntology, TreatmentWithReferences
from argeval.utils import TokenUsage

# Type alias for JSON Schema Draft 2020-12 compliant dictionaries
PatientParameterSchema = dict[str, Any]

# Constant for the root (topic) argument ID
TOPIC_ARGUMENT_ID = "topic"


class BackgroundKnowledge(BaseModel):
    """Background knowledge used for making recommendations.

    Attributes:
        source_metadata: A dictionary mapping source IDs to their corresponding metadata.
        source_chunks: A dictionary mapping source IDs to lists of extracted chunks.
    """

    source_metadata: dict[str, ExtractionMetadata]
    source_chunks: dict[str, list[Chunk]]

    @staticmethod
    def from_extraction_results(
        extraction_results: list[ExtractionResult],
    ) -> "BackgroundKnowledge":
        """Create BackgroundKnowledge from a list of ExtractionResults.

        Args:
            extraction_results: A list of ExtractionResult objects containing
                extracted information from relevant sources.

        Returns:
            A BackgroundKnowledge object containing the source metadata and chunks
            organized by source ID.
        """
        source_metadata = {}
        source_chunks = {}
        for result in extraction_results:
            source_id = result.metadata.source_id
            source_metadata[source_id] = result.metadata
            source_chunks[source_id] = result.chunks
        return BackgroundKnowledge(
            source_metadata=source_metadata,
            source_chunks=source_chunks,
        )

    def retrieve_treatment_knowledge(
        self, treatment_id: str, ontology: TreatmentOntology
    ) -> dict[str, list[Chunk]]:
        """Retrieve background knowledge relevant to a specific treatment.

        Args:
            treatment_id: The ID of the treatment for which to retrieve knowledge.
            ontology: The treatment ontology containing treatment information.

        Returns:
            A dictionary mapping source IDs to lists of chunks relevant to the specified treatment.
        """
        treatment = ontology.get_treatment_by_id(treatment_id)
        if treatment is None:
            raise ValueError(f"Treatment with ID {treatment_id} not found in ontology.")

        relevant_chunks: dict[str, list[Chunk]] = {}
        for source_id, chunk_ids in treatment.references_by_guideline.items():
            chunks = self.source_chunks.get(source_id, [])
            relevant_chunks[source_id] = [
                chunk for chunk in chunks if chunk.id in chunk_ids
            ]

        return relevant_chunks


class SourceReference(BaseModel):
    """Source reference for an explanation, linking to the background knowledge.

    Attributes:
        source_id: The ID of the source document from which the information was extracted.
        chunk_id: The ID of the specific chunk within the source document that supports the claim.
        text_span: The specific text span from the chunk that is relevant to the claim.
    """

    source_id: str
    chunk_id: int
    text_span: str


class TreatmentRecommendationOutput(BaseModel):
    """Output format for LLM treatment recommendation response."""

    reasoning: str = Field(
        ..., description="Step-by-step reasoning about the treatment suitability"
    )
    explanation: str = Field(
        ...,
        description="Clear explanation of why this treatment is or isn't suitable for the patient, with reference numbers [1], [2], etc.",
    )
    recommendation_score: float = Field(
        ...,
        description="Score from 0.0 to 1.0 indicating treatment suitability (1.0 = highly recommended, 0.0 = not recommended)",
        ge=0.0,
        le=1.0,
    )
    references: dict[int, SourceReference] = Field(
        default_factory=dict,
        description="Dictionary mapping reference numbers to source references",
    )


class MinedArgument(BaseModel):
    """A mined argument with its supporting sources.

    Attributes:
        text: The textual content of the argument.
        sources: List of source references supporting this argument.
    """

    text: str = Field(..., description="The textual content of the argument")
    sources: list[ArgumentSource] = Field(
        default_factory=list,
        description="List of source references supporting this argument",
    )


class ArgumentMiningOutput(BaseModel):
    """Output format for argument mining LLM response.

    Attributes:
        reasoning: Step-by-step reasoning about the argument mining process.
        supporting_arguments: List of arguments supporting the claim.
        attacking_arguments: List of arguments attacking the claim.
    """

    reasoning: str = Field(
        ..., description="Step-by-step reasoning about argument mining"
    )
    supporting_arguments: list[MinedArgument] = Field(
        default_factory=list,
        description="Arguments that support the claim",
    )
    attacking_arguments: list[MinedArgument] = Field(
        default_factory=list,
        description="Arguments that attack the claim",
    )


class UncertaintyEstimationOutput(BaseModel):
    """Output format for uncertainty estimation LLM response.

    Attributes:
        reasoning: Step-by-step reasoning about the uncertainty estimation.
        base_score: The estimated base score/strength of the argument (0.0 to 1.0).
    """

    reasoning: str = Field(
        ..., description="Step-by-step reasoning about uncertainty estimation"
    )
    confidence_score: float = Field(
        ...,
        description="Confidence score from 0.0 to 1.0 indicating argument strength",
        ge=0.0,
        le=1.0,
    )


class ArgumentCondition(BaseModel):
    """Applicability condition for an argument.

    The condition defines when a general argument is relevant to a specific
    patient. It consists of a natural language description (for documentation
    and interpretability) and a JSON sub-schema that can be validated against
    a patient parameters object.

    The JSON sub-schema follows a *cautious inclusion* design:
    - It does NOT require any properties (missing values pass validation).
    - It does NOT set `additionalProperties` to false.
    - It only constrains property values when they are present.

    This means arguments are included by default when patient information
    is incomplete, preferring to include potentially relevant arguments
    over excluding them due to missing data.

    Attributes:
        description: Human-readable description of when this argument applies.
        json_schema: JSON sub-schema (Draft 2020-12) for patient parameter
            validation.
    """

    description: str = Field(
        ...,
        description="Natural language description of when this argument applies",
    )
    json_schema: dict[str, Any] = Field(
        ...,
        description="JSON sub-schema for validating patient parameters",
    )


class ConditionalArgument(BaseModel):
    """A general argument associated with an applicability condition.

    Unlike patient-specific arguments in ArgLLM, conditional arguments are
    mined once from clinical guidelines without reference to any individual
    patient. They become active in a patient-specific framework only when
    the patient's parameters satisfy the associated condition.

    Attributes:
        id: Unique identifier within its framework.
        text: Textual content of the argument.
        base_score: Base strength (0.0–1.0) when the condition is met.
        sources: Guideline source references.
        condition: Applicability condition.
    """

    id: str
    text: str
    base_score: float = Field(default=0.5, ge=0.0, le=1.0)
    sources: list[ArgumentSource] = Field(default_factory=list)
    condition: ArgumentCondition = Field(
        default_factory=lambda: ArgumentCondition(
            description="Always applicable",
            json_schema={"type": "object"},
        )
    )


class GeneralArgumentationFramework(BaseModel):
    """A general (patient-independent) argumentation framework for a treatment.

    Contains conditional arguments that can be *instantiated* for a specific
    patient by evaluating each argument's condition against the patient's
    parameters.

    Attributes:
        treatment_id: ID of the treatment this framework evaluates.
        claim: The root claim being evaluated.
        root_base_score: Base score for the root (topic) argument.
        arguments: Mapping of argument IDs to conditional arguments.
        relations: Relations between arguments (attack/support).
    """

    treatment_id: str
    claim: str
    root_base_score: float = Field(default=0.5, ge=0.0, le=1.0)
    arguments: dict[str, ConditionalArgument] = Field(default_factory=dict)
    relations: list[Relation] = Field(default_factory=list)

    def instantiate(self, patient_parameters: dict[str, Any]) -> ArgumentationFramework:
        """Instantiate a patient-specific argumentation framework.

        Arguments whose conditions are not satisfied by the patient parameters
        are removed. Arguments whose targets have been removed are also removed
        via cascading removal, since they have no meaningful target.

        Args:
            patient_parameters: Patient parameter values to validate conditions
                against.

        Returns:
            A standard `ArgumentationFramework` containing only the
            applicable arguments, ready for evaluation with argumentation
            semantics.
        """
        validator_cls = Draft202012Validator

        # First, determine which arguments satisfy their conditions.
        active_arg_ids: set[str] = set()
        for arg_id, arg in self.arguments.items():
            try:
                validator_cls(arg.condition.json_schema).validate(patient_parameters)
                active_arg_ids.add(arg_id)
            except ValidationError:
                pass

        # Perform cascade removal, removing arguments whose targets have been removed.
        target_of: dict[str, str] = {}
        for rel in self.relations:
            target_of[rel.source_id] = rel.target_id

        # The root is always present.
        present_ids = active_arg_ids | {TOPIC_ARGUMENT_ID}

        # Progressively remove arguments whose targets are not present until
        # none are left.
        changed = True
        while changed:
            changed = False
            to_remove: set[str] = set()
            for arg_id in active_arg_ids:
                if arg_id in target_of and target_of[arg_id] not in present_ids:
                    to_remove.add(arg_id)
            if to_remove:
                active_arg_ids -= to_remove
                present_ids -= to_remove
                changed = True

        # Build the instantiated AF
        af = ArgumentationFramework()

        # Root argument (always present).
        af.add_argument(
            Argument(
                id=TOPIC_ARGUMENT_ID,
                text=self.claim,
                base_score=self.root_base_score,
                sources=[],
            )
        )

        # Active conditional arguments → standard arguments.
        for arg_id in active_arg_ids:
            cond_arg = self.arguments[arg_id]
            af.add_argument(
                Argument(
                    id=cond_arg.id,
                    text=cond_arg.text,
                    base_score=cond_arg.base_score,
                    sources=cond_arg.sources,
                )
            )

        # Relations between active arguments.
        for rel in self.relations:
            if rel.source_id in active_arg_ids:
                af.add_relation(rel)

        return af


class MinedGeneralArgument(BaseModel):
    """A mined argument from the general argument mining LLM response.

    Attributes:
        text: Textual content of the argument.
        sources: Source references supporting this argument.
        condition_description: Natural language description of when this
            argument applies to a patient.
    """

    text: str = Field(..., description="The textual content of the argument")
    sources: list[ArgumentSource] = Field(
        default_factory=list,
        description="Source references supporting this argument",
    )
    condition_description: str = Field(
        ...,
        description=(
            "Natural language description of the patient conditions "
            "under which this argument is applicable"
        ),
    )


class GeneralArgumentMiningOutput(BaseModel):
    """LLM response for general (patient-independent) argument mining.

    Attributes:
        reasoning: Step-by-step reasoning about argument mining.
        supporting_arguments: Arguments supporting the claim.
        attacking_arguments: Arguments attacking the claim.
        new_parameters: New patient parameter property definitions to be
            merged into the unified schema.
    """

    reasoning: str = Field(
        ..., description="Step-by-step reasoning about argument mining"
    )
    supporting_arguments: list[MinedGeneralArgument] = Field(
        default_factory=list,
        description="Arguments that support the claim",
    )
    attacking_arguments: list[MinedGeneralArgument] = Field(
        default_factory=list,
        description="Arguments that attack the claim",
    )


class ConditionFormalisationOutput(BaseModel):
    """LLM response for formalising an argument's applicability condition.

    Attributes:
        reasoning: Step-by-step reasoning about condition formalisation.
        condition_schema: JSON sub-schema defining argument applicability.
        updated_schema: Complete updated patient parameter JSON Schema.
    """

    reasoning: str = Field(
        ..., description="Step-by-step reasoning about condition formalisation"
    )
    condition_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object"},
        description="JSON sub-schema for the applicability condition",
    )
    updated_schema: PatientParameterSchema = Field(
        ...,
        description=(
            "Complete updated patient parameter JSON Schema (Draft 2020-12), "
            "including all existing properties and any refinements"
        ),
    )


class PatientParameterExtractionOutput(BaseModel):
    """LLM response for extracting patient parameters from a case description.

    Attributes:
        reasoning: Step-by-step reasoning about parameter extraction.
        parameters: Extracted patient parameters as key-value pairs matching
            the unified schema.
    """

    reasoning: str = Field(
        ..., description="Step-by-step reasoning about parameter extraction"
    )
    parameters: dict[str, Any] = Field(
        ...,
        description="Extracted parameter values matching the schema",
    )


class ArgEvalMiningResult(BaseModel):
    """Result of the ArgEval offline mining process.

    Attributes:
        treatment_frameworks: Mapping of treatment IDs to general AFs.
        patient_parameter_schema: Unified JSON Schema (Draft 2020-12) for
            patient parameters.
        token_usage: Accumulated LLM token usage during mining.
    """

    treatment_frameworks: dict[str, GeneralArgumentationFramework] = Field(
        default_factory=dict,
    )
    patient_parameter_schema: PatientParameterSchema = Field(
        ...,
        description="Unified JSON Schema (Draft 2020-12) for patient parameters",
    )
    token_usage: TokenUsage = Field(
        default_factory=TokenUsage,
    )

    def save_to_json(self, output_path: str | Path) -> None:
        """Save mining result to a JSON file.

        Args:
            output_path: Path to save the JSON file.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.model_dump(), f, indent=2, ensure_ascii=False)

    @staticmethod
    def load_from_json(path: str | Path) -> "ArgEvalMiningResult":
        """Load mining result from a JSON file.

        Args:
            path: Path to the JSON file.

        Returns:
            Loaded `ArgEvalMiningResult`.
        """
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return ArgEvalMiningResult(**data)


class RecommendationResult(BaseModel):
    """Resulting treatment recommendations from a model.

    Attributes:
        model_type: The type of the model (e.g., "llm-baseline").
        model_id: An identifier of the used LLM.
        treatments: A dictionary of treatments for which the model
            provided recommendations.
        treatment_scores: A dictionary mapping treatment IDs to their
            corresponding scores.
        token_usage: Token usage information from LLM calls during recommendation.
    """

    model_type: str
    model_id: str
    treatments: dict[str, TreatmentWithReferences]
    treatment_scores: dict[str, float]
    token_usage: TokenUsage = Field(
        default_factory=TokenUsage,
        description="Token usage information from LLM calls during recommendation",
    )


class TextualRecommendationResult(RecommendationResult):
    """Recommendation results with textual explanations.

    Attributes:
        explanations: A dictionary mapping treatment IDs to their corresponding
            textual explanations.
        source_references: A dictionary mapping treatment IDs to the source
            references supporting the associated explanations.
    """

    result_type: Literal["textual"] = "textual"
    explanations: dict[str, str]
    source_references: dict[str, dict[int, SourceReference]]


class ArgumentativeRecommendationResult(RecommendationResult):
    """Recommendation results with argumentative explanations.

    Attributes:
        semantics: Argumentation semantics used for evaluation.
        explanations: A dictionary mapping treatment IDs to their corresponding
            argumentative explanations, represented as AFs.
    """

    result_type: Literal["argumentative"] = "argumentative"
    semantics: ArgumentationSemanticsName
    explanations: dict[str, ArgumentationFramework]


class ArgEvalRecommendationResult(RecommendationResult):
    """Recommendation results from the ArgEval system.

    Attributes:
        semantics: Argumentation semantics used for evaluation.
        explanations: A dictionary mapping treatment IDs to their corresponding
            argumentative explanations, represented as AFs.
        patient_parameters: Extracted patient parameters.
    """

    result_type: Literal["argeval"] = "argeval"
    semantics: ArgumentationSemanticsName
    explanations: dict[str, ArgumentationFramework]
    patient_parameters: dict[str, Any]


def convert_argumentative_result(
    result: ArgumentativeRecommendationResult,
    *,
    max_depth: int | None = None,
    semantics: ArgumentationSemanticsName | None = None,
    conservativeness: float = 1.0,
    reset_root_base_score: bool = False,
) -> ArgumentativeRecommendationResult:
    """Convert an ArgumentativeRecommendationResult by modifying depth, semantics, or root base scores.

    Args:
        result: The original argumentation result to convert
        max_depth: Maximum argument depth to include (0 = root only, 1 = root + direct
            arguments, 2 = root + direct + second-level, etc.). If None, all arguments
            are kept. Must be >= 0 if specified.
        semantics: New argumentation semantics to use ("qe" or "dfquad"). If None,
            uses the original semantics from the result.
        conservativeness: Conservativeness parameter for semantics (default: 1.0).
            Higher values result in smaller argument strength updates.
        reset_root_base_score: If True, set all root argument base scores to 0.5
            before evaluation. This allows comparison between models that estimate
            root base scores vs. those that use a fixed 0.5 value.

    Returns:
        A new ArgumentativeRecommendationResult with the specified modifications applied.
        The original result is not modified.

    Raises:
        ValueError: If max_depth is negative or if specified semantics is not supported.
    """
    # Validation
    if max_depth is not None and max_depth < 0:
        raise ValueError(f"max_depth must be >= 0, got {max_depth}")

    if semantics is not None and semantics not in SUPPORTED_SEMANTICS:
        raise ValueError(
            f"Unsupported semantics '{semantics}'. "
            f"Supported options: {list(SUPPORTED_SEMANTICS.keys())}"
        )

    # Use original semantics if not specified
    eval_semantics: ArgumentationSemanticsName
    if semantics is not None:
        eval_semantics = semantics
    else:
        if result.semantics not in SUPPORTED_SEMANTICS:
            raise ValueError(
                f"Original result has unsupported semantics '{result.semantics}'. "
                f"Supported options: {list(SUPPORTED_SEMANTICS.keys())}"
            )
        eval_semantics = result.semantics

    # Deep copy the entire result to avoid modifying the original
    new_result = copy.deepcopy(result)
    new_result.semantics = eval_semantics

    # Modify each argumentation framework and re-evaluate if needed
    for treatment_id, af in new_result.explanations.items():
        # Apply modifications
        modified_af = af
        if max_depth is not None:
            modified_af = modified_af.prune_by_depth(max_depth)
        if reset_root_base_score:
            modified_af = modified_af.reset_root_base_score(0.5)

        new_result.explanations[treatment_id] = modified_af

        # Re-evaluate following any modifications
        strengths = modified_af.evaluate_strengths(
            semantics=eval_semantics,
            conservativeness=conservativeness,
        )
        new_result.treatment_scores[treatment_id] = strengths[modified_af.root.id]

    return new_result
