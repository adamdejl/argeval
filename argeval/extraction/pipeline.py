"""High-level pipeline for PDF extraction, chunking, and refinement."""

from pathlib import Path

from .pdf_converter import PdfConverter
from .chunker import DocumentChunker
from .refiners import ChunkRefiner
from .types import ExtractionMetadata, ExtractionResult
from ..utils import TokenUsage


class PdfExtractionPipeline:
    """End-to-end pipeline for extracting and refining chunks from PDFs."""

    def __init__(
        self,
        converter: PdfConverter,
        chunker: DocumentChunker,
        refiners: list[ChunkRefiner] | None = None,
    ):
        """
        Initialize extraction pipeline with dependency injection.

        Args:
            converter: PDF converter instance
            chunker: Document chunker instance
            refiners: Optional list of chunk refiners to apply in sequence
        """
        self.converter = converter
        self.chunker = chunker
        self.refiners = refiners or []

    def process_pdf(
        self,
        pdf_path: str | Path,
        source_name: str = "Unknown Document",
        source_id: str | None = None,
        verbose: bool = False,
    ) -> ExtractionResult:
        """
        Process a PDF through the full extraction pipeline.

        Args:
            pdf_path: Path to PDF file
            source_name: Human-readable name for the source document
            source_id: Optional unique identifier for the source document
            verbose: Whether to print progress information

        Returns:
            ExtractionResult with refined chunks and metadata
        """
        pdf_path = Path(pdf_path)

        if verbose:
            print(f"Processing PDF: {pdf_path}")
            print(f"{'=' * 80}")

        # Step 1: Convert PDF to structured document
        if verbose:
            print("\n[1/3] Converting PDF to structured document...")
        conversion_result = self.converter.convert(pdf_path)

        # Step 2: Chunk the document
        if verbose:
            print("[2/3] Chunking document...")
        chunks = self.chunker.chunk_document(conversion_result.document)
        if verbose:
            print(f"  ✓ Created {len(chunks)} chunks")

        # Step 3: Apply refiners in sequence and collect token usage
        total_token_usage = TokenUsage()
        if self.refiners:
            if verbose:
                print(f"[3/3] Applying {len(self.refiners)} refiners in sequence...")
            for i, refiner in enumerate(self.refiners, 1):
                if verbose:
                    print(f"  Applying refiner {i}/{len(self.refiners)}...")
                refiner.lifetime_token_usage = TokenUsage()
                chunks = refiner.refine_chunks(chunks, verbose=verbose)
                total_token_usage += refiner.lifetime_token_usage
                if verbose:
                    print(f"  ✓ Refiner {i} complete: {len(chunks)} chunks")
        else:
            if verbose:
                print("[3/3] No refiners configured, skipping refinement")

        if verbose:
            print(f"\n{'=' * 80}")
            print(f"✓ Processing complete: {len(chunks)} chunks")

        # Create result
        result_id = source_id or pdf_path.stem
        return ExtractionResult(
            chunks=chunks,
            metadata=ExtractionMetadata(
                source_file=str(pdf_path),
                source_name=source_name,
                source_id=result_id,
            ),
            token_usage=total_token_usage,
        )
