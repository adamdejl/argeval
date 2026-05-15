"""Document chunking using hybrid semantic chunking."""

from copy import deepcopy

from docling_core.types.doc.document import (
    DoclingDocument,
    DOCUMENT_TOKENS_EXPORT_LABELS,
)
from docling_core.types.doc.labels import DocItemLabel
from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingDocSerializer,
    ChunkingSerializerProvider,
)
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.serializer.markdown import MarkdownParams
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

from .types import Chunk
from .utils import normalize_text


class CustomSerializerProvider(ChunkingSerializerProvider):
    """Custom serializer that excludes non-pertinent document elements."""

    def get_serializer(self, doc: DoclingDocument) -> ChunkingDocSerializer:
        """Create a serializer for the document."""
        # Ignore non-pertinent document elements
        labels = deepcopy(DOCUMENT_TOKENS_EXPORT_LABELS)
        labels.remove(DocItemLabel.TABLE)
        labels.remove(DocItemLabel.PICTURE)
        labels.remove(DocItemLabel.PAGE_HEADER)
        labels.remove(DocItemLabel.PAGE_FOOTER)
        labels.remove(DocItemLabel.FOOTNOTE)
        labels.remove(DocItemLabel.CAPTION)

        return ChunkingDocSerializer(
            doc=doc,
            params=MarkdownParams(
                labels=labels,
                image_placeholder="",
                page_break_placeholder="<!-- page break -->",
            ),
        )


class DocumentChunker:
    """Chunks documents into semantically coherent pieces."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-Embedding-8B",
        max_tokens: int = 1024,
        normalize: bool = True,
        serializer_provider: ChunkingSerializerProvider | None = None,
    ):
        """
        Initialize document chunker.

        Args:
            model_id: HuggingFace model ID for tokenization
            max_tokens: Maximum tokens per chunk
            normalize: Whether to normalize chunk text
            serializer_provider: Custom serializer provider
        """
        self.max_tokens = max_tokens
        self.model_id = model_id
        self.normalize = normalize
        self.serializer_provider = serializer_provider or CustomSerializerProvider()

        # Initialize tokenizer
        self.tokenizer: BaseTokenizer = HuggingFaceTokenizer(
            tokenizer=AutoTokenizer.from_pretrained(model_id),
            max_tokens=max_tokens,
        )

        # Initialize chunker
        self.chunker = HybridChunker(
            tokenizer=self.tokenizer,
            serializer_provider=self.serializer_provider,
        )

    def chunk_document(self, document: DoclingDocument) -> list[Chunk]:
        """
        Chunk a document into semantic pieces.

        Args:
            document: Docling document to chunk

        Returns:
            List of chunks with metadata
        """
        chunks = []
        chunk_id = 1

        for chunk in self.chunker.chunk(document):
            # Get chunk text
            chunk_text = self.chunker.contextualize(chunk=chunk)

            # Normalize if enabled
            if self.normalize:
                chunk_text = normalize_text(chunk_text)

            # Count tokens
            num_tokens = self.tokenizer.count_tokens(text=chunk_text)

            # Extract document item references
            doc_items_refs = []
            if chunk.meta and hasattr(chunk.meta, "doc_items"):
                doc_items_refs = [item.self_ref for item in chunk.meta.doc_items]  # type: ignore

            chunks.append(
                Chunk(
                    id=chunk_id,
                    text=chunk_text,
                    tokens=num_tokens,
                    doc_items_refs=doc_items_refs,
                    meta=chunk.meta,
                )
            )
            chunk_id += 1

        return chunks

    def count_tokens(self, text: str) -> int:
        """
        Count tokens in a text string.

        Args:
            text: Text to count tokens in

        Returns:
            Number of tokens
        """
        return self.tokenizer.count_tokens(text=text)
