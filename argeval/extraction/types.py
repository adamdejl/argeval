"""Data models for PDF extraction and chunking."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from ..utils import TokenUsage

# Make sure to update the prompt in `LlmRelevanceChunkRefiner`
# if you change this.
type ChunkContentType = Literal[
    "text", "figure", "table", "bibliography", "header", "footer", "other"
]


class Chunk(BaseModel):
    """Represents a document chunk with metadata."""

    id: int
    text: str
    tokens: int
    doc_items_refs: list[str] = Field(default_factory=list)
    context_preamble: str | None = None
    original_chunk_ids: list[int] = Field(default_factory=list)

    def __init__(self, **data):
        """Initialize chunk with automatic original_chunk_ids setup."""
        # If original_chunk_ids not provided, default to [id]
        if "original_chunk_ids" not in data and "id" in data:
            data["original_chunk_ids"] = [data["id"]]
        super().__init__(**data)


class RefinedChunkOutput(BaseModel):
    """Pydantic model for a single refined chunk from LLM."""

    text: str = Field(..., description="The refined and corrected chunk text")
    context_preamble: str | None = Field(
        None, description="Brief context summary if chunk was split"
    )
    original_chunk_ids: list[int] = Field(
        ..., description="IDs of original chunks combined"
    )


class IntermediateChunkOutput(BaseModel):
    """Pydantic model for intermediate chunk from LLM."""

    text: str = Field(..., description="Unused portion of context chunks")
    original_chunk_id: int = Field(..., description="ID of original chunk")


class LLMResponse(BaseModel):
    """Pydantic model for complete LLM response."""

    reasoning: str = Field(
        ...,
        description="Reasoning about refinement decisions",
    )
    refined_chunks: list[RefinedChunkOutput] = Field(
        ..., description="List of refined chunks"
    )
    intermediate_chunks: list[IntermediateChunkOutput] = Field(
        default_factory=list, description="Unprocessed context chunks"
    )


class ChunkRelevanceResponse(BaseModel):
    """Pydantic model for chunk relevance assessment."""

    reasoning: str = Field(..., description="Brief explanation of the score")
    content_type: ChunkContentType = Field(
        ..., description="Type of content (text, figure, table, bibliography, etc.)"
    )
    relevance_score: int = Field(
        ..., description="Numerical relevance score (0-10)", ge=0, le=10
    )


class ExtractionMetadata(BaseModel):
    """Metadata for the extraction process."""

    source_file: str
    source_name: str
    source_id: str


class ExtractionResult(BaseModel):
    """Result of PDF extraction and chunking process."""

    chunks: list[Chunk]
    metadata: ExtractionMetadata
    token_usage: TokenUsage = Field(
        default_factory=TokenUsage,
        description="Token usage information from LLM calls during extraction",
    )

    @property
    def total_chunks(self) -> int:
        """Total number of chunks."""
        return len(self.chunks)

    @property
    def total_tokens(self) -> int:
        """Total number of tokens across all chunks."""
        return sum(chunk.tokens for chunk in self.chunks)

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
        """Print a summary of the extraction result."""
        # Display summary statistics
        print("=" * 80)
        print("Refined chunks summary")
        print("=" * 80)

        print(f"\nTotal chunks: {len(self.chunks)}")

        # Token statistics
        all_tokens = [c.tokens for c in self.chunks]
        print("\nToken statistics:")
        print(f"  Min tokens: {min(all_tokens)}")
        print(f"  Max tokens: {max(all_tokens)}")
        print(f"  Average tokens: {sum(all_tokens) / len(all_tokens):.1f}")

        # Display all refined chunks
        print(f"\n{'=' * 80}")
        print("All refined chunks")
        print("=" * 80)

        for i, chunk in enumerate(self.chunks, 1):
            title = f"Chunk {i} (Tokens: {chunk.tokens}, Original IDs: {chunk.original_chunk_ids}, Item Refs: {chunk.doc_items_refs})"
            print(f"\n—————[ {title} ]—————")
            print(chunk.text)
            print()
