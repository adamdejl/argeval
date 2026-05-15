"""ArgEval general argumentation framework miner."""

from typing import Any, cast

from jsonschema.validators import Draft202012Validator
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

from argeval.argumentation.framework import Relation, RelationType
from argeval.extraction import Chunk
from argeval.ontology import TreatmentOntology
from argeval.utils import (
    ReasoningEffort,
    TokenUsage,
    call_llm,
    parse_llm_json_response,
)

from ..prompts import (
    ArgEvalAmPromptBuilder,
    ArgEvalUePromptBuilder,
    ArgEvalConditionPromptBuilder,
)
from ..types import (
    TOPIC_ARGUMENT_ID,
    ArgumentCondition,
    ArgEvalMiningResult,
    BackgroundKnowledge,
    ConditionFormalisationOutput,
    ConditionalArgument,
    GeneralArgumentMiningOutput,
    UncertaintyEstimationOutput,
    GeneralArgumentationFramework,
    PatientParameterSchema,
)


def create_empty_schema() -> PatientParameterSchema:
    """
    Create an empty JSON Schema for patient parameters.

    Returns:
        Empty JSON Schema (Draft 2020-12) with no properties
    """
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }


class ArgEvalMiner:
    """Mines general argumentation frameworks from clinical guidelines."""

    def __init__(
        self,
        *,
        model_id: str,
        depth: int = 1,
        estimate_root_base_score: bool = False,
        use_scheme: bool = False,
        max_tokens: int = 16384,
        temperature: float | None = None,
        reasoning_effort: ReasoningEffort = "medium",
        api_base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        treatment_claim_template: str = (
            "The treatment '{treatment_name}' is recommended as one of "
            "the suitable treatment options."
        ),
    ):
        """Initialize the ArgEval miner.

        Args:
            model_id: Model ID to use for mining.
            depth: Maximum depth for recursive argument mining (1 = only
                direct arguments for the root claim).
            estimate_root_base_score: Whether to estimate root base scores
                via LLM (`True`) or keep them at 0.5 (`False`).
            use_scheme: Whether to include the argument scheme and critical
                questions in the mining prompt.
            max_tokens: Maximum tokens per LLM response.
            temperature: Sampling temperature.
            reasoning_effort: Reasoning effort level (for supported models).
            api_base_url: Base URL for LLM API.
            api_key: API key for LLM service.
            treatment_claim_template: Template for generating treatment claims.
                Must include `{treatment_name}` placeholder.
        """
        self.client = OpenAI(base_url=api_base_url, api_key=api_key)
        self.model_id = model_id
        self.depth = depth
        self.estimate_root_base_score = estimate_root_base_score
        self.use_scheme = use_scheme
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.reasoning_effort: ReasoningEffort = reasoning_effort
        self.treatment_claim_template = treatment_claim_template

        self.am_prompt_builder = ArgEvalAmPromptBuilder()
        self.ue_prompt_builder = ArgEvalUePromptBuilder()
        self.condition_prompt_builder = ArgEvalConditionPromptBuilder()

    def mine(
        self,
        treatment_ontology: TreatmentOntology,
        background_knowledge: BackgroundKnowledge,
        verbose: bool = False,
    ) -> ArgEvalMiningResult:
        """Mine general argumentation frameworks for all treatments.

        Args:
            treatment_ontology: Ontology containing available treatments.
            background_knowledge: Extracted guideline information organised
                by source.
            verbose: Whether to print progress information.

        Returns:
            ArgEvalMiningResult with per-treatment frameworks and
            a unified patient parameter schema.
        """
        if verbose:
            print(f"\n{'=' * 80}")
            print("ArgEval mining")
            print(f"{'=' * 80}")
            print(
                f"Mining frameworks for "
                f"{len(treatment_ontology.treatments)} treatment(s)"
            )
            print(f"Max depth: {self.depth}")
            print(
                f"Root base score estimation: "
                f"{'enabled' if self.estimate_root_base_score else 'disabled (0.5)'}"
            )

        self.token_usage = TokenUsage()
        current_schema = create_empty_schema()
        treatment_frameworks: dict[str, GeneralArgumentationFramework] = {}

        for i, treatment_with_refs in enumerate(treatment_ontology.treatments, start=1):
            treatment = treatment_with_refs.treatment
            if verbose:
                print(f"\n{'-' * 80}")
                print(
                    f"Treatment {i}/{len(treatment_ontology.treatments)}: "
                    f"{treatment.name}"
                )
                print(f"{'-' * 80}")

            # Retrieve relevant guidelines for this treatment.
            relevant_knowledge = background_knowledge.retrieve_treatment_knowledge(
                treatment.id, treatment_ontology
            )

            # Generate the root treatment claim.
            claim = self.treatment_claim_template.format(
                treatment_name=treatment.name,
            )

            # Build the general AF for this treatment.
            framework, current_schema = self._build_general_framework(
                treatment_id=treatment.id,
                claim=claim,
                background_knowledge=relevant_knowledge,
                current_schema=current_schema,
                verbose=verbose,
            )
            treatment_frameworks[treatment.id] = framework

            if verbose:
                n_args = len(framework.arguments)
                n_rels = len(framework.relations)
                print(f"  Framework: {n_args} argument(s), {n_rels} relation(s)")

        if verbose:
            n_params = len(current_schema.get("properties", {}))
            print(f"\n{'=' * 80}")
            print(
                f"Mining complete: {len(treatment_frameworks)} framework(s), "
                f"{n_params} parameter(s)"
            )
            print(f"{'=' * 80}\n")

        return ArgEvalMiningResult(
            treatment_frameworks=treatment_frameworks,
            patient_parameter_schema=current_schema,
            token_usage=self.token_usage,
        )

    def _build_general_framework(
        self,
        treatment_id: str,
        claim: str,
        background_knowledge: dict[str, list[Chunk]],
        current_schema: PatientParameterSchema,
        verbose: bool = False,
    ) -> tuple[GeneralArgumentationFramework, PatientParameterSchema]:
        """Build a general AF for one treatment, updating the parameter schema.

        Args:
            treatment_id: Treatment identifier.
            claim: Root treatment claim text.
            background_knowledge: Relevant guideline chunks.
            current_schema: Current unified parameter schema (may be extended).
            verbose: Whether to print progress.

        Returns:
            Tuple of (GeneralArgumentationFramework, updated schema).
        """
        framework = GeneralArgumentationFramework(
            treatment_id=treatment_id,
            claim=claim,
            root_base_score=0.5,
        )

        # Recursively mine arguments, constructing an AF without base scores
        if verbose:
            print(f"  Phase 1: Mining arguments (max depth: {self.depth})...")

        self._mine_arguments_recursively(
            framework=framework,
            target_arg_id=TOPIC_ARGUMENT_ID,
            target_claim=claim,
            background_knowledge=background_knowledge,
            current_depth=1,
            verbose=verbose,
        )

        # Estimate the base scores for all arguments (including root, if enabled)
        if verbose:
            n_args = len(framework.arguments)
            extra = " + root" if self.estimate_root_base_score else ""
            print(
                f"  Phase 2: Estimating base scores for {n_args} argument(s){extra}..."
            )

        if self.estimate_root_base_score:
            if verbose:
                print("    Estimating root base score...")
            score, usage = self._estimate_base_score(
                argument=claim,
                background_knowledge=background_knowledge,
                target_claim=None,
                is_support=None,
            )
            self.token_usage += usage
            framework.root_base_score = score

        for arg_id, arg in framework.arguments.items():
            if verbose:
                print(f"    Estimating base score for {arg_id}...")

            relations_from = [r for r in framework.relations if r.source_id == arg_id]
            assert len(relations_from) == 1, (
                f"Argument {arg_id} has {len(relations_from)} outgoing "
                f"relations; expected exactly 1 (tree structure)."
            )
            rel = relations_from[0]

            if rel.target_id == TOPIC_ARGUMENT_ID:
                target_text = claim
            else:
                target_text = framework.arguments[rel.target_id].text

            is_support = rel.type == "support"

            score, usage = self._estimate_base_score(
                argument=arg.text,
                condition_description=arg.condition.description,
                background_knowledge=background_knowledge,
                target_claim=target_text,
                is_support=is_support,
            )
            self.token_usage += usage
            arg.base_score = score

        # Extract argument conditions and refine the parameter schema
        if verbose:
            print(
                f"  Phase 3: Formalising conditions for "
                f"{len(framework.arguments)} argument(s)..."
            )

        for arg_id, arg in framework.arguments.items():
            if verbose:
                print(f"    Formalising condition for {arg_id}...")

            result, usage = self._formalise_condition(
                argument=arg.text,
                condition_description=arg.condition.description,
                current_schema=current_schema,
            )
            self.token_usage += usage

            # Accept the updated schema post-validation.
            current_schema = result.updated_schema

            # Update the argument's condition.
            arg.condition = ArgumentCondition(
                description=arg.condition.description,
                json_schema=result.condition_schema,
            )

        if verbose:
            print(f"  Framework complete for treatment {treatment_id}")

        return framework, current_schema

    def _mine_arguments_recursively(
        self,
        framework: GeneralArgumentationFramework,
        target_arg_id: str,
        target_claim: str,
        background_knowledge: dict[str, list[Chunk]],
        current_depth: int,
        verbose: bool = False,
    ):
        """Recursively mine arguments up to the specified depth.

        Args:
            framework: The framework being built.
            target_arg_id: ID of the argument to mine arguments for.
            target_claim: Text of the target argument.
            background_knowledge: Relevant guideline chunks.
            current_schema: Current parameter schema.
            current_depth: Current recursion depth (1 = root's children).
            verbose: Whether to print progress.
        """
        if current_depth > self.depth:
            return

        if verbose:
            indent = "  " * (current_depth + 1)
            print(f"{indent}Mining at depth {current_depth} for: {target_arg_id}")

        # LLM call: mine general arguments.
        mined_output, usage = self._mine_arguments(
            claim=target_claim,
            background_knowledge=background_knowledge,
        )
        self.token_usage += usage

        if verbose:
            indent = "  " * (current_depth + 1)
            print(
                f"{indent}Found "
                f"{len(mined_output.supporting_arguments)} supporting, "
                f"{len(mined_output.attacking_arguments)} attacking argument(s)"
            )

        # Add mined arguments to the framework.
        # Use parent-prefixed IDs to guarantee uniqueness at depth > 1.
        new_arg_ids: list[str] = []
        arg_counter = 0

        for arg_type, mined_args in [
            ("support", mined_output.supporting_arguments),
            ("attack", mined_output.attacking_arguments),
        ]:
            for mined_arg in mined_args:
                arg_id = f"{target_arg_id}←{arg_counter}"
                arg_counter += 1

                cond_arg = ConditionalArgument(
                    id=arg_id,
                    text=mined_arg.text,
                    base_score=0.5,  # Placeholder, will be estimated later
                    sources=mined_arg.sources,
                    condition=ArgumentCondition(
                        description=mined_arg.condition_description,
                        # Placeholder, will be extracted later
                        json_schema={"type": "object"},
                    ),
                )
                framework.arguments[arg_id] = cond_arg
                framework.relations.append(
                    Relation(
                        source_id=arg_id,
                        target_id=target_arg_id,
                        type=cast(RelationType, arg_type),
                    )
                )
                new_arg_ids.append(arg_id)

        # Recurse for deeper levels.
        if current_depth < self.depth:
            for arg_id in new_arg_ids:
                self._mine_arguments_recursively(
                    framework=framework,
                    target_arg_id=arg_id,
                    target_claim=framework.arguments[arg_id].text,
                    background_knowledge=background_knowledge,
                    current_depth=current_depth + 1,
                    verbose=verbose,
                )

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _mine_arguments(
        self,
        claim: str,
        background_knowledge: dict[str, list[Chunk]],
    ) -> tuple[GeneralArgumentMiningOutput, TokenUsage]:
        """Mine general arguments for a claim using the LLM.

        Args:
            claim: The claim to mine arguments for.
            background_knowledge: Relevant guideline chunks.

        Returns:
            Tuple of (parsed output, token usage).
        """
        prompt = self.am_prompt_builder.build(
            claim=claim,
            background_knowledge=background_knowledge,
            use_scheme=self.use_scheme,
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

        return (
            parse_llm_json_response(response_text, GeneralArgumentMiningOutput),
            token_usage,
        )

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _estimate_base_score(
        self,
        argument: str,
        background_knowledge: dict[str, list[Chunk]],
        condition_description: str | None = None,
        target_claim: str | None = None,
        is_support: bool | None = None,
    ) -> tuple[float, TokenUsage]:
        """Estimate the base score for a single argument using the LLM.

        Args:
            argument: The argument text.
            background_knowledge: Relevant guideline chunks.
            condition_description: Natural language description of the argument's applicability condition.
            target_claim: The claim this argument targets (`None` for root).
            is_support: Whether this is a supporting argument.

        Returns:
            Tuple of (base score float, token usage).
        """
        prompt = self.ue_prompt_builder.build(
            argument=argument,
            condition_description=condition_description,
            background_knowledge=background_knowledge,
            target_claim=target_claim,
            is_support=is_support,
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

        result = parse_llm_json_response(response_text, UncertaintyEstimationOutput)
        return result.confidence_score, token_usage

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _formalise_condition(
        self,
        argument: str,
        condition_description: str,
        current_schema: PatientParameterSchema,
    ) -> tuple[ConditionFormalisationOutput, TokenUsage]:
        """Formalise a condition schema and refine the parameter schema.

        Args:
            argument: The argument text.
            condition_description: Natural language condition.
            current_schema: Current parameter schema.

        Returns:
            Tuple of (parsed output, token usage).

        Raises:
            ValueError: If validation fails (triggers retry via tenacity).
        """
        prompt = self.condition_prompt_builder.build(
            argument=argument,
            condition_description=condition_description,
            current_schema=current_schema,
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

        result = parse_llm_json_response(response_text, ConditionFormalisationOutput)

        # Validate the condition schema.
        self._validate_condition_schema(result.condition_schema, result.updated_schema)

        # Validate the updated parameter schema.
        self._validate_schema_update(
            current_schema=current_schema,
            updated_schema=result.updated_schema,
            raise_on_error=True,
        )

        return result, token_usage

    @staticmethod
    def _validate_condition_schema(
        condition_schema: dict[str, Any],
        parameter_schema: PatientParameterSchema,
    ) -> None:
        """Validate a condition schema generated by the LLM.

        Raises `ValueError` on invalid schemas, which triggers a retry
        via tenacity.

        Args:
            condition_schema: The condition JSON sub-schema to validate.
            parameter_schema: The (updated) patient parameter schema.

        Raises:
            ValueError: If the condition schema is structurally invalid.
        """
        # Must use correct JSON Schema draft
        if (
            condition_schema.get("$schema")
            != "https://json-schema.org/draft/2020-12/schema"
        ):
            raise ValueError("Condition schema must use correct JSON Schema draft")

        # Must be a valid JSON Schema.
        try:
            Draft202012Validator.check_schema(condition_schema)
        except Exception as e:
            raise ValueError(f"Invalid condition JSON Schema: {e}")

        # Must not have required properties (cautious inclusion).
        if condition_schema.get("required"):
            raise ValueError("Condition schema must not have required properties")

        # Must not restrict additional properties.
        if condition_schema.get("additionalProperties") is False:
            raise ValueError(
                "Condition schema must not set additionalProperties to false"
            )

        # All referenced properties should exist in the parameter schema.
        condition_props = condition_schema.get("properties", {})
        schema_props = parameter_schema.get("properties", {})
        unknown_props = set(condition_props.keys()) - set(schema_props.keys())
        if unknown_props:
            raise ValueError(
                f"Condition references unknown parameters: {unknown_props}. "
                f"Available: {set(schema_props.keys())}"
            )

    @staticmethod
    def _validate_schema_update(
        current_schema: PatientParameterSchema,
        updated_schema: PatientParameterSchema,
        raise_on_error: bool = True,
    ) -> bool:
        """Validate that a schema update is safe.

        Ensures no parameters or enum values are lost, the schema is
        structurally valid, and all constraints from the `parameters/`
        module are satisfied.

        Args:
            current_schema: The schema before the update.
            updated_schema: The proposed updated schema.
            raise_on_error: If True, raises `ValueError` on failure

        Returns:
            True if valid, False otherwise (when `raise_on_error` is False)

        Raises:
            ValueError: If validation fails and `raise_on_error` is True.
        """

        def _fail(msg: str) -> bool:
            print(f"WARNING: Schema update validation failed: {msg}")
            if raise_on_error:
                raise ValueError(msg)
            return False

        # Must use correct JSON Schema draft
        if (
            updated_schema.get("$schema")
            != "https://json-schema.org/draft/2020-12/schema"
        ):
            return _fail("Updated schema must use correct JSON Schema draft")

        # Check structural validity
        try:
            Draft202012Validator.check_schema(updated_schema)
        except Exception as e:
            return _fail(f"Invalid JSON Schema: {e}")

        if updated_schema.get("type") != "object":
            return _fail("Schema type must be 'object'")

        properties = updated_schema.get("properties", {})
        if not isinstance(properties, dict):
            return _fail("Schema 'properties' must be a dictionary")

        if updated_schema.get("required"):
            return _fail(
                f"Schema should not have required properties, "
                f"but found: {updated_schema['required']}"
            )

        if updated_schema.get("additionalProperties") is not False:
            return _fail("Updated schema must set additionalProperties to false")

        # Ensure no parameters were lost
        current_params = set(current_schema.get("properties", {}).keys())
        updated_params = set(properties.keys())

        if not current_params.issubset(updated_params):
            missing = current_params - updated_params
            return _fail(
                f"Updated schema is missing {len(missing)} parameter(s): {missing}"
            )

        # Run per-property checks
        current_properties = current_schema.get("properties", {})
        for param_name, param_def in properties.items():
            if not isinstance(param_def, dict):
                return _fail(f"Property '{param_name}' definition is not a dictionary")

            if "type" not in param_def:
                return _fail(f"Property '{param_name}' missing type")

            if not param_def.get("description"):
                return _fail(f"Property '{param_name}' missing description")

            # Ensure no enum values were lost and types didn't change for existing parameters.
            if param_name in current_properties:
                old_def = current_properties[param_name]
                old_enum = old_def.get("enum")
                new_enum = param_def.get("enum")

                if old_enum is not None:
                    if new_enum is None:
                        return _fail(
                            f"Property '{param_name}': enum was removed. "
                            f"Previous values: {old_enum}"
                        )

                    old_set = set(str(v) for v in old_enum)
                    new_set = set(str(v) for v in new_enum)
                    lost_values = old_set - new_set
                    if lost_values:
                        return _fail(
                            f"Property '{param_name}': enum values were removed: "
                            f"{lost_values}. Previous: {old_enum}, "
                            f"Updated: {new_enum}"
                        )

                # Type checks
                old_type = old_def.get("type")
                new_type = param_def.get("type")
                if old_type and new_type and old_type != new_type:
                    return _fail(
                        f"Property '{param_name}': type changed from "
                        f"'{old_type}' to '{new_type}'"
                    )

        return True
