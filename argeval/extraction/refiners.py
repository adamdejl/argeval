"""Components for refining text chunks extracted from PDF documents."""

from copy import deepcopy
from typing import Protocol, override

from openai import OpenAI
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
)

from .types import (
    Chunk,
    ChunkContentType,
    LLMResponse,
    ChunkRelevanceResponse,
)
from .prompts import OcrRefinementPromptBuilder, RelevancePromptBuilder
from ..utils import ReasoningEffort, TokenUsage, call_llm, parse_llm_json_response


class TokenCounter(Protocol):
    """Protocol for token counting function."""

    def count_tokens(self, text: str) -> int:
        """
        Count the number of tokens in the given text.

        Args:
            text: The text to count tokens for.

        Returns:
            Number of tokens in the text.
        """
        ...


class ChunkRefiner(Protocol):
    """Protocol for chunk refiners."""

    lifetime_token_usage: TokenUsage

    def refine_chunks(self, chunks: list[Chunk], verbose: bool = False) -> list[Chunk]:
        """
        Refine a list of document chunks.

        Args:
            chunks: List of chunks to refine
            verbose: Whether to print progress information

        Returns:
            List of refined chunks
        """
        ...


class LlmOcrChunkRefiner(ChunkRefiner):
    """Refines document chunks using an LLM to correct OCR errors."""

    def __init__(
        self,
        model_id: str,
        token_counter: TokenCounter,
        num_primary_chunks: int = 2,
        num_secondary_chunks: int = 2,
        max_tokens: int = 16384,
        temperature: float | None = None,
        reasoning_effort: ReasoningEffort = "medium",
        api_base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
    ):
        """
        Initialize chunk refiner.

        Args:
            model_id: Model ID to use for refinement
            token_counter: Object providing token counting function
            num_primary_chunks: Number of primary chunks to refine per iteration
            num_secondary_chunks: Number of context chunks to provide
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
        self.token_counter = token_counter
        self.num_primary_chunks = num_primary_chunks
        self.num_secondary_chunks = num_secondary_chunks
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.reasoning_effort: ReasoningEffort = reasoning_effort
        self.prompt_builder = OcrRefinementPromptBuilder()
        self.lifetime_token_usage = TokenUsage()

    @override
    def refine_chunks(self, chunks: list[Chunk], verbose: bool = False) -> list[Chunk]:
        """
        Refine a list of document chunks using LLM.

        Args:
            chunks: List of chunks to refine
            verbose: Whether to print progress information

        Returns:
            List of refined chunks
        """
        refined_output: list[Chunk] = []
        intermediate_chunks: list[Chunk] = []
        current_chunk_idx = 0

        iteration = 1
        max_iterations = len(chunks) + 5  # Safety limit

        while (
            current_chunk_idx < len(chunks) or intermediate_chunks
        ) and iteration <= max_iterations:
            if verbose:
                print(f"\n{'=' * 80}")
                print(f"Iteration {iteration}")
                print(f"{'=' * 80}")

            # Prepare chunks for this iteration
            chunks_to_process = intermediate_chunks.copy()

            # Add N new chunks
            chunks_needed = self.num_primary_chunks - len(chunks_to_process)
            end_idx = min(current_chunk_idx + chunks_needed, len(chunks))
            chunks_to_process.extend(chunks[current_chunk_idx:end_idx])
            current_chunk_idx = end_idx

            # Add C context chunks
            context_end_idx = min(
                current_chunk_idx + self.num_secondary_chunks, len(chunks)
            )
            context_chunks = chunks[current_chunk_idx:context_end_idx]
            current_chunk_idx = context_end_idx

            if verbose:
                print(
                    f"Processing {len(chunks_to_process)} chunks + {len(context_chunks)} context chunks"
                )
                print(f"Chunk IDs to refine: {[c.id for c in chunks_to_process]}")
                if context_chunks:
                    print(f"Context chunk IDs: {[c.id for c in context_chunks]}")

            # Create prompt and call LLM
            prompt = self.prompt_builder.build(chunks_to_process, context_chunks)

            if verbose:
                print("\nCalling LLM API...")

            # Call LLM with retry logic
            parsed_response, usage = self._call_llm_with_retry(prompt)
            self.lifetime_token_usage += usage

            if verbose:
                print(f"\nRefined chunks: {len(parsed_response.refined_chunks)}")
                print(
                    f"Intermediate chunks: {len(parsed_response.intermediate_chunks)}"
                )

            # Process refined chunks
            for rc in parsed_response.refined_chunks:
                tokens = self.token_counter.count_tokens(rc.text)

                # Collect item refs from original chunks
                doc_items_refs = []
                for orig_id in rc.original_chunk_ids:
                    for chunk in chunks_to_process + context_chunks:
                        if chunk.id == orig_id:
                            doc_items_refs.extend(chunk.doc_items_refs)
                            break

                # Create new chunk with refined content
                refined_chunk = Chunk(
                    id=len(refined_output) + 1,  # New sequential ID
                    text=rc.text,
                    tokens=tokens,
                    doc_items_refs=doc_items_refs,
                    context_preamble=rc.context_preamble,
                    original_chunk_ids=rc.original_chunk_ids,
                )
                refined_output.append(refined_chunk)

                if verbose:
                    print(
                        f"  ✓ Refined chunk (IDs: {rc.original_chunk_ids}) - {tokens} tokens"
                    )

            # Update intermediate chunks
            intermediate_chunks = []
            for ic in parsed_response.intermediate_chunks:
                tokens = self.token_counter.count_tokens(ic.text)

                # Preserve item refs
                orig_refs = []
                for chunk in context_chunks:
                    if chunk.id == ic.original_chunk_id:
                        orig_refs = chunk.doc_items_refs
                        break

                intermediate_chunks.append(
                    Chunk(
                        id=ic.original_chunk_id,
                        text=ic.text,
                        tokens=tokens,
                        doc_items_refs=orig_refs,
                    )
                )

            iteration += 1

        if verbose:
            print(f"\n{'=' * 80}")
            print("Processing complete")
            print(f"{'=' * 80}")
            print(f"Total refined chunks: {len(refined_output)}")

        return refined_output

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _call_llm_with_retry(
        self, prompt: str, verbose: bool = False
    ) -> tuple[LLMResponse, TokenUsage]:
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

        return parse_llm_json_response(response_text, LLMResponse), token_usage


class LlmRelevanceChunkRefiner(ChunkRefiner):
    """Filters document chunks based on customizable relevance criteria using an LLM."""

    def __init__(
        self,
        model_id: str,
        relevance_criteria: str,
        relevance_threshold: float = 5.0,
        allowed_content_types: list[ChunkContentType] | None = None,
        max_tokens: int = 16384,
        temperature: float | None = None,
        reasoning_effort: ReasoningEffort = "medium",
        api_base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
    ):
        """
        Initialize relevance-based chunk refiner.

        Args:
            model_id: Model ID to use for relevance assessment
            relevance_criteria: Custom criteria for determining chunk relevance
            relevance_threshold: Minimum relevance score (0-10) for keeping chunks
            allowed_content_types: List of allowed content types (None = allow all)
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
        self.relevance_criteria = relevance_criteria
        self.relevance_threshold = relevance_threshold
        self.allowed_content_types = allowed_content_types
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.reasoning_effort: ReasoningEffort = reasoning_effort
        self.prompt_builder = RelevancePromptBuilder()
        self.lifetime_token_usage = TokenUsage()

    @override
    def refine_chunks(self, chunks: list[Chunk], verbose: bool = False) -> list[Chunk]:
        """
        Filter chunks based on relevance criteria.

        Args:
            chunks: List of chunks to filter
            verbose: Whether to print progress information

        Returns:
            List of relevant chunks that meet the filtering criteria
        """
        if not chunks:
            return []

        if verbose:
            print(f"\n{'=' * 80}")
            print("Relevance-based filtering")
            print(f"{'=' * 80}")
            print(f"Total input chunks: {len(chunks)}")
            print(f"Relevance threshold: {self.relevance_threshold}")
            if self.allowed_content_types:
                print(f"Allowed content types: {', '.join(self.allowed_content_types)}")

        # Process each chunk individually
        filtered_chunks: list[Chunk] = []
        for i, chunk in enumerate(chunks, 1):
            if verbose:
                print(f"\nProcessing chunk {i}/{len(chunks)} (ID: {chunk.id})...")

            # Create prompt and call LLM for this chunk
            prompt = self.prompt_builder.build(self.relevance_criteria, chunk)
            chunk_score, usage = self._call_llm_with_retry(prompt)
            self.lifetime_token_usage += usage

            # Check content type filter
            if (
                self.allowed_content_types
                and chunk_score.content_type not in self.allowed_content_types
            ):
                if verbose:
                    print(
                        f"  ✗ Chunk {chunk.id}: content type '{chunk_score.content_type}' not allowed"
                    )
                continue

            # Check relevance threshold
            if chunk_score.relevance_score < self.relevance_threshold:
                if verbose:
                    print(
                        f"  ✗ Chunk {chunk.id}: relevance {chunk_score.relevance_score:.1f} < {self.relevance_threshold} "
                        f"({chunk_score.content_type})"
                    )
                continue

            # Chunk passes all filters
            new_chunk = deepcopy(chunk)
            new_chunk.id = len(filtered_chunks) + 1  # Reassign ID
            filtered_chunks.append(new_chunk)
            if verbose:
                print(
                    f"  ✓ Chunk {chunk.id}: relevance {chunk_score.relevance_score:.1f} "
                    f"({chunk_score.content_type})"
                )

        if verbose:
            print(f"\n{'=' * 80}")
            print("Filtering complete")
            print(f"{'=' * 80}")
            print(f"Filtered chunks: {len(filtered_chunks)}/{len(chunks)}")

        return filtered_chunks

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _call_llm_with_retry(
        self, prompt: str, verbose: bool = False
    ) -> tuple[ChunkRelevanceResponse, TokenUsage]:
        """
        Call LLM API with retry logic for relevance assessment.

        Args:
            prompt: The prompt to send to the LLM
            verbose: Whether to print LLM reasoning

        Returns:
            Tuple of (parsed chunk relevance score, token usage)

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
            response_text, ChunkRelevanceResponse
        ), token_usage
