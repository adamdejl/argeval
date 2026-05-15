"""Components for mining treatment options from medical guideline documents."""

import json
from pathlib import Path

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

from .types import (
    Treatment,
    TreatmentReference,
    TreatmentWithReferences,
    TreatmentOntology,
    ChunkAnalysisResponse,
)
from .prompts import TreatmentMiningPromptBuilder
from ..extraction.types import ExtractionResult
from ..utils import ReasoningEffort, TokenUsage, call_llm, parse_llm_json_response


class TreatmentMiner:
    """Mines treatment options from medical guideline documents using an LLM."""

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
        Initialize treatment miner.

        Args:
            model_id: Model ID to use for mining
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
        self.prompt_builder = TreatmentMiningPromptBuilder()

    def mine_treatments(
        self,
        extraction_result_paths: list[str | Path],
        medicine_field: str = "oncology",
        condition_name_full: str = "glioblastoma (GBM)",
        condition_name_short: str = "GBM",
        verbose: bool = False,
    ) -> TreatmentOntology:
        """
        Mine treatment options from multiple guideline documents.

        Args:
            extraction_result_paths: List of paths to JSON files containing ExtractionResult objects
            medicine_field: Medical field relevant to the treatments (e.g., oncology)
            condition_name_full: Full name of the medical condition
            condition_name_short: Short name or abbreviation of the medical condition
            verbose: Whether to print progress information

        Returns:
            TreatmentOntology containing all discovered treatments with references
        """
        if verbose:
            print(f"\n{'=' * 80}")
            print("Treatment mining")
            print(f"{'=' * 80}")
            print(f"Processing {len(extraction_result_paths)} guideline(s)")

        token_usage = TokenUsage()

        # Load all extraction results
        extraction_results: list[ExtractionResult] = []
        for path in extraction_result_paths:
            path = Path(path)
            if verbose:
                print(f"\nLoading: {path}")

            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                extraction_results.append(ExtractionResult(**data))

        # Initialize mining state
        discovered_treatments: list[Treatment] = []
        treatment_references: dict[str, list[TreatmentReference]] = {}

        # Process each guideline
        total_chunks_processed = 0
        for extraction_result in extraction_results:
            guideline_id = extraction_result.metadata.source_id
            guideline_name = extraction_result.metadata.source_name

            if verbose:
                print(f"\n{'-' * 80}")
                print(f"Processing guideline: {guideline_name}")
                print(f"Total chunks: {len(extraction_result.chunks)}")
                print(f"{'-' * 80}")

            # Process each chunk in the guideline
            for chunk in extraction_result.chunks:
                total_chunks_processed += 1

                if verbose:
                    print(
                        f"\nChunk {chunk.id}/{len(extraction_result.chunks)} "
                        f"({chunk.tokens} tokens)"
                    )

                # Create prompt with current state
                prompt = self.prompt_builder.build(
                    chunk_text=chunk.text,
                    existing_treatments=discovered_treatments,
                    medicine_field=medicine_field,
                    condition_name_full=condition_name_full,
                    condition_name_short=condition_name_short,
                )

                # Call LLM to analyze chunk
                response, usage = self._call_llm_with_retry(prompt, verbose=False)
                token_usage += usage

                # Add newly discovered treatments
                if response.new_treatments:
                    if verbose:
                        print(
                            f"  Found {len(response.new_treatments)} new treatment(s):"
                        )
                    for new_treatment in response.new_treatments:
                        # Validate that parent treatments exist
                        if new_treatment.is_variant_of:
                            for parent_id in new_treatment.is_variant_of:
                                parent_exists = any(
                                    t.id == parent_id for t in discovered_treatments
                                )
                                if not parent_exists:
                                    # Check if parent is being added in same batch
                                    parent_in_batch = any(
                                        t.id == parent_id
                                        for t in response.new_treatments
                                    )
                                    if not parent_in_batch:
                                        print(
                                            f"WARNING: Treatment '{new_treatment.name}' (ID: {new_treatment.id}) "
                                            f"references parent ID '{parent_id}' which doesn't exist. "
                                            f"Skipping is_variant_of relationship."
                                        )
                                        new_treatment.is_variant_of.remove(parent_id)

                        discovered_treatments.append(new_treatment)
                        treatment_references[new_treatment.id] = [
                            TreatmentReference(
                                guideline_id=guideline_id,
                                guideline_name=guideline_name,
                                chunk_id=chunk.id,
                            )
                        ]
                        if verbose:
                            variant_info = ""
                            if new_treatment.is_variant_of:
                                variant_info = f" [variant of: {', '.join(new_treatment.is_variant_of)}]"
                            print(
                                f"    + {new_treatment.name} (ID: {new_treatment.id}){variant_info}"
                            )

                # Process mentioned treatments and their new aliases
                if response.mentioned_previous_treatments:
                    new_alias_count = 0
                    existing_mention_count = 0

                    for mention in response.mentioned_previous_treatments:
                        treatment_id = mention.treatment_id

                        # Find the treatment by ID
                        treatment = None
                        for t in discovered_treatments:
                            if t.id == treatment_id:
                                treatment = t
                                break

                        if treatment is None:
                            print(
                                f"WARNING: Mentioned treatment ID '{treatment_id}' not found in discovered treatments list. "
                                f"Available IDs: {[t.id for t in discovered_treatments]}"
                            )
                            continue

                        # Add new aliases to this treatment
                        for alias in mention.aliases_found:
                            if (
                                alias not in treatment.aliases
                                and alias != treatment.name
                            ):
                                treatment.aliases.append(alias)
                                new_alias_count += 1
                                if verbose:
                                    print(
                                        f"    + New alias '{alias}' -> {treatment.name}"
                                    )

                        # Record the reference
                        reference = TreatmentReference(
                            guideline_id=guideline_id,
                            guideline_name=guideline_name,
                            chunk_id=chunk.id,
                        )
                        # Use the treatment ID for storage
                        if treatment.id not in treatment_references:
                            treatment_references[treatment.id] = []
                        if reference not in treatment_references[treatment.id]:
                            treatment_references[treatment.id].append(reference)

                        # Count existing treatment mentions (not new ones)
                        if treatment.id not in [t.id for t in response.new_treatments]:
                            existing_mention_count += 1

                    if verbose and existing_mention_count > 0:
                        print(
                            f"  Referenced {existing_mention_count} existing treatment(s)"
                        )
                    if verbose and new_alias_count > 0:
                        print(f"  Total new aliases: {new_alias_count}")

        # Build final result
        treatments_with_refs = []
        for treatment in discovered_treatments:
            refs = treatment_references.get(treatment.id, [])
            treatments_with_refs.append(
                TreatmentWithReferences(treatment=treatment, references=refs)
            )

        result = TreatmentOntology(
            treatments=treatments_with_refs, token_usage=token_usage
        )

        if verbose:
            print(f"\n{'=' * 80}")
            print("Mining complete")
            print(f"{'=' * 80}")
            print(f"Total chunks processed: {total_chunks_processed}")
            print(f"Total unique treatments: {result.total_treatments}")
            print(f"Total treatment mentions: {result.total_mentions}")

        return result

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _call_llm_with_retry(
        self, prompt: str, verbose: bool = False
    ) -> tuple[ChunkAnalysisResponse, TokenUsage]:
        """
        Call LLM API with retry logic.

        Args:
            prompt: The prompt to send to the LLM
            verbose: Whether to print LLM reasoning

        Returns:
            Tuple of (parsed chunk analysis response, token usage)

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
            response_text, ChunkAnalysisResponse
        ), token_usage
