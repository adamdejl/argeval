"""ArgLLM-style model for treatment recommendation with argumentative explanations."""

from typing import cast, override

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

from .recommender import RecommenderModel

from .prompts import ArgLlmsAmPromptBuilder, ArgLlmsUePromptBuilder
from .types import (
    ArgumentMiningOutput,
    ArgumentativeRecommendationResult,
    BackgroundKnowledge,
    UncertaintyEstimationOutput,
)
from argeval.argumentation import (
    Argument,
    ArgumentationFramework,
    Relation,
    RelationType,
)
from argeval.argumentation.framework import (
    ArgumentationSemanticsName,
)
from argeval.ontology import TreatmentOntology, TreatmentWithReferences
from argeval.utils import (
    ReasoningEffort,
    TokenUsage,
    call_llm,
    parse_llm_json_response,
)
from .types import TOPIC_ARGUMENT_ID


class ArgLlmRecommender(RecommenderModel[ArgumentativeRecommendationResult]):
    """ArgLLM-style model for providing treatment recommendations with argumentative explanations.

    This model uses an LLM to mine attacking and supporting arguments for treatment claims,
    estimates base scores for each argument, constructs argumentation frameworks, and
    evaluates them using argumentation semantics to produce final recommendation scores.
    """

    def __init__(
        self,
        *,
        model_id: str,
        semantics: ArgumentationSemanticsName = "qe",
        conservativeness: float = 1.0,
        depth: int = 1,
        estimate_root_base_score: bool = False,
        use_scheme: bool = False,
        max_tokens: int = 16384,
        temperature: float | None = None,
        reasoning_effort: ReasoningEffort = "medium",
        api_base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        treatment_claim_template: str = "The treatment '{treatment_name}' is recommended as one of the suitable options for the given patient.",
    ):
        """
        Initialize the ArgLLM recommender.

        Args:
            model_id: Model ID to use for recommendations
            semantics: Argumentation semantics to use ("qe" or "dfquad")
            conservativeness: Conservativeness parameter for argumentation semantics
            depth: Maximum depth for recursive argument mining (1 = only direct arguments,
                2 = arguments about arguments, etc.)
            estimate_root_base_score: Whether to estimate base score for root argument (True)
                or set it to 0.5 (False)
            use_scheme: Whether to include the argument scheme and critical questions in the prompt.
                Defaults to False.
            max_tokens: Maximum tokens in LLM response
            temperature: Sampling temperature
            reasoning_effort: Reasoning effort level (if supported by model)
            api_base_url: Base URL for LLM API
            api_key: API key for LLM service
            treatment_claim_template: Template for generating treatment claims. Must include
                "{treatment_name}" placeholder for treatment name.
        """
        self.client = OpenAI(
            base_url=api_base_url,
            api_key=api_key,
        )
        self.model_id = model_id
        self.semantics: ArgumentationSemanticsName = semantics
        self.conservativeness = conservativeness
        self.depth = depth
        self.estimate_root_base_score = estimate_root_base_score
        self.use_scheme = use_scheme
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.reasoning_effort: ReasoningEffort = reasoning_effort
        self.treatment_claim_template = treatment_claim_template

        self.am_prompt_builder = ArgLlmsAmPromptBuilder()
        self.ue_prompt_builder = ArgLlmsUePromptBuilder()

    @override
    def recommend_treatments(
        self,
        patient_information: str,
        treatment_ontology: TreatmentOntology,
        background_knowledge: BackgroundKnowledge,
        verbose: bool = False,
    ) -> ArgumentativeRecommendationResult:
        """Generate treatment recommendations with argumentative explanations.

        Args:
            patient_information: A string containing relevant patient information
                (e.g., symptoms, diagnosis, medical history).
            treatment_ontology: An ontology containing available treatments and
                their relationships.
            background_knowledge: A background knowledge object containing
                extracted information from the relevant sources.
            verbose: Whether to print progress information.

        Returns:
            An ArgumentativeRecommendationResult containing treatment recommendations
            and argumentation frameworks explaining each recommendation.
        """
        if verbose:
            print(f"\n{'=' * 80}")
            print("ArgLLM treatment recommendation")
            print(f"{'=' * 80}")
            print(f"Evaluating {len(treatment_ontology.treatments)} treatment(s)")
            print(f"Semantics: {self.semantics}")
            print(f"Conservativeness: {self.conservativeness}")
            print(f"Max depth: {self.depth}")
            print(
                f"Root base score estimation: {'Enabled' if self.estimate_root_base_score else 'Disabled (0.5)'}"
            )

        token_usage = TokenUsage()
        treatments: dict[str, TreatmentWithReferences] = {}
        treatment_scores: dict[str, float] = {}
        explanations: dict[str, ArgumentationFramework] = {}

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

            # Create claim for this treatment
            claim = self.treatment_claim_template.format(
                treatment_name=treatment_with_refs.treatment.name
            )

            # Build and evaluate argumentation framework
            af, usage = self._build_argumentation_framework(
                claim=claim,
                patient_information=patient_information,
                background_knowledge=relevant_knowledge,
                verbose=verbose,
            )
            token_usage += usage

            # Evaluate strengths using argumentation semantics
            strengths = af.evaluate_strengths(
                semantics=self.semantics, conservativeness=self.conservativeness
            )

            # Get final score from root argument
            root_strength = strengths[af.root.id]

            # Store results
            treatments[treatment_with_refs.treatment.id] = treatment_with_refs
            treatment_scores[treatment_with_refs.treatment.id] = root_strength
            explanations[treatment_with_refs.treatment.id] = af

            if verbose:
                print(f"Score: {root_strength:.2f}")
                print(
                    f"Arguments: {len(af.arguments)} total, {len(af.relations)} relations"
                )

        if verbose:
            print(f"\n{'=' * 80}")
            print(f"✓ Successfully evaluated {len(treatments)} treatment(s)")
            print(f"{'=' * 80}\n")

        return ArgumentativeRecommendationResult(
            model_type="argllm",
            model_id=self.model_id,
            semantics=self.semantics,
            treatments=treatments,
            treatment_scores=treatment_scores,
            explanations=explanations,
            token_usage=token_usage,
        )

    def _build_argumentation_framework(
        self,
        claim: str,
        patient_information: str,
        background_knowledge: dict[str, list],
        verbose: bool = False,
    ) -> tuple[ArgumentationFramework, TokenUsage]:
        """Build an argumentation framework for a treatment claim.

        Args:
            claim: The treatment claim to evaluate
            patient_information: Patient clinical information
            background_knowledge: Relevant guideline chunks
            verbose: Whether to print progress information

        Returns:
            Tuple of (ArgumentationFramework with evaluated argument strengths, token usage)
        """
        # Create argumentation framework and root argument
        af = ArgumentationFramework()
        root_arg = Argument(
            id=TOPIC_ARGUMENT_ID,
            text=claim,
            base_score=0.5,  # Will be updated if estimate_root_base_score is True
            sources=[],
        )
        af.add_argument(root_arg)

        # Mine arguments recursively
        if verbose:
            print(f"  Building argumentation framework (max depth: {self.depth})...")

        token_usage = TokenUsage()
        token_usage += self._mine_arguments_recursively(
            af=af,
            target_arg=root_arg,
            target_claim=claim,
            patient_information=patient_information,
            background_knowledge=background_knowledge,
            current_depth=1,
            verbose=verbose,
        )

        # Estimate base scores for all arguments
        if verbose:
            total_args = len(af.arguments) - 1  # Exclude root
            if self.estimate_root_base_score:
                total_args += 1
            print(f"  Estimating base scores for {total_args} argument(s)...")

        # Estimate root base score if requested
        if self.estimate_root_base_score:
            if verbose:
                print("    Estimating base score for root argument...")
            root_arg.base_score, usage = self._estimate_base_score(
                argument=root_arg.text,
                patient_information=patient_information,
                background_knowledge=background_knowledge,
            )
            token_usage += usage

        # Estimate base scores for all other arguments
        for arg_id, arg in af.arguments.items():
            if arg_id == TOPIC_ARGUMENT_ID:
                continue

            if verbose:
                print(f"    Estimating base score for argument {arg_id}...")

            # Determine the target claim and parent relation type for this argument
            relations_from = af.get_relations_from(arg_id)
            assert len(relations_from) == 1, (
                f"Argument {arg_id} has {len(relations_from)} outgoing relations, AF is not a tree."
            )
            relation = relations_from[0]
            target_arg = af.arguments[relation.target_id]
            is_support = relation.type == "support"

            arg.base_score, usage = self._estimate_base_score(
                argument=arg.text,
                patient_information=patient_information,
                target_claim=target_arg.text,
                is_support=is_support,
                background_knowledge=background_knowledge,
            )
            token_usage += usage

        if verbose:
            print(
                f"  Framework complete: {len(af.arguments)} arguments, {len(af.relations)} relations"
            )

        return af, token_usage

    def _mine_arguments_recursively(
        self,
        af: ArgumentationFramework,
        target_arg: Argument,
        target_claim: str,
        patient_information: str,
        background_knowledge: dict[str, list],
        current_depth: int,
        verbose: bool = False,
    ) -> TokenUsage:
        """Recursively mine arguments for a target argument up to the specified depth.

        Args:
            af: The argumentation framework being built
            target_arg: The argument for which to mine attackers/supporters
            target_claim: The claim text of the target argument
            patient_information: Patient clinical information
            background_knowledge: Relevant guideline chunks
            current_depth: Current depth in the recursion (1 = direct arguments for root)
            verbose: Whether to print progress information

        Returns:
            TokenUsage accumulated during argument mining
        """
        token_usage = TokenUsage()

        if current_depth > self.depth:
            return token_usage

        if verbose:
            indent = "  " * (current_depth + 1)
            print(
                f"{indent}Mining arguments at depth {current_depth} for: {target_arg.id}"
            )

        # Mine arguments for the target
        mined_args, usage = self._mine_arguments(
            claim=target_claim,
            patient_information=patient_information,
            background_knowledge=background_knowledge,
        )
        token_usage += usage

        if verbose:
            indent = "  " * (current_depth + 1)
            print(
                f"{indent}Found {len(mined_args.supporting_arguments)} supporting and {len(mined_args.attacking_arguments)} attacking arguments"
            )

        # Track newly added arguments for recursive processing
        new_arguments: list[Argument] = []
        arg_counter = 0
        for arg_type, arg_list in [
            ("support", mined_args.supporting_arguments),
            ("attack", mined_args.attacking_arguments),
        ]:
            for mined_arg in arg_list:
                arg_id = f"{target_arg.id}←{arg_counter}"
                arg_counter += 1

                arg = Argument(
                    id=arg_id,
                    text=mined_arg.text,
                    base_score=0.5,  # Placeholder, will be estimated later
                    sources=mined_arg.sources,
                )
                af.add_argument(arg)
                af.add_relation(
                    Relation(
                        source_id=arg_id,
                        target_id=target_arg.id,
                        type=cast(RelationType, arg_type),
                    )
                )
                new_arguments.append(arg)

        # Recursively mine arguments for each newly added argument
        if current_depth < self.depth:
            for arg in new_arguments:
                token_usage += self._mine_arguments_recursively(
                    af=af,
                    target_arg=arg,
                    target_claim=arg.text,
                    patient_information=patient_information,
                    background_knowledge=background_knowledge,
                    current_depth=current_depth + 1,
                    verbose=verbose,
                )

        return token_usage

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _mine_arguments(
        self,
        claim: str,
        patient_information: str,
        background_knowledge: dict[str, list],
    ) -> tuple[ArgumentMiningOutput, TokenUsage]:
        """Mine arguments for a claim using LLM.

        Args:
            claim: The claim to mine arguments for
            patient_information: Patient clinical information
            background_knowledge: Relevant guideline chunks

        Returns:
            Tuple of (ArgumentMiningOutput with supporting and attacking arguments, token usage)
        """
        prompt = self.am_prompt_builder.build(
            claim=claim,
            patient_information=patient_information,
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

        return parse_llm_json_response(response_text, ArgumentMiningOutput), token_usage

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _estimate_base_score(
        self,
        argument: str,
        patient_information: str,
        *,
        target_claim: str | None = None,
        is_support: bool | None = None,
        background_knowledge: dict[str, list],
    ) -> tuple[float, TokenUsage]:
        """Estimate base score for a single argument using LLM.

        Args:
            argument: The argument text
            patient_information: Patient clinical information
            target_claim: The claim this argument relates to (None for root)
            is_support: Whether this is a supporting argument
            background_knowledge: Relevant guideline chunks

        Returns:
            Tuple of (estimated base score (0.0 to 1.0), token usage)
        """
        prompt = self.ue_prompt_builder.build(
            argument=argument,
            patient_information=patient_information,
            target_claim=target_claim,
            is_support=is_support,
            background_knowledge=background_knowledge,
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
