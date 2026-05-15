from argeval.extraction import (
    PdfConverter,
    DocumentChunker,
    ChunkRefiner,
    LlmOcrChunkRefiner,
    LlmRelevanceChunkRefiner,
    TokenCounter,
    PdfExtractionPipeline,
    GBM_RELEVANCE_CRITERIA,
)

from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-8B"
MAX_TOKENS = 1024

GUIDELINES = {
    "ESMO": {
        "path": "../data/ESMO.pdf",
        "source_name": "European Society for Medical Oncology (ESMO) Clinical Practice Guidelines",
    },
    "NCCN-GBM": {
        "path": "../data/NCCN-GBM.pdf",
        "source_name": "National Comprehensive Cancer Network (NCCN) Clinical Practice Guidelines",
    },
    "NICE-GBM": {
        "path": "../data/NICE-GBM.pdf",
        "source_name": "National Institute for Health and Care Excellence (NICE) Clinical Practice Guidance",
    },
    "SNO-EANO-GBM": {
        "path": "../data/SNO-EANO-GBM.pdf",
        "source_name": "Society for Neuro-Oncology (SNO) and European Association of Neuro-Oncology (EANO) Guidelines",
    },
}


def main():
    converter = PdfConverter()

    chunker = DocumentChunker(
        model_id=EMBEDDING_MODEL,
        max_tokens=MAX_TOKENS,
        normalize=True,
    )

    token_counter: TokenCounter = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(EMBEDDING_MODEL), max_tokens=MAX_TOKENS
    )
    refiners: list[ChunkRefiner] = [
        LlmOcrChunkRefiner(
            model_id="openai/gpt-oss-20b",
            token_counter=token_counter,
            num_primary_chunks=2,
            num_secondary_chunks=2,
            max_tokens=16384,
            temperature=1.0,
            reasoning_effort="medium",
        ),
        LlmRelevanceChunkRefiner(
            model_id="openai/gpt-oss-20b",
            relevance_criteria=GBM_RELEVANCE_CRITERIA,
            allowed_content_types=["text"],
            max_tokens=16384,
            temperature=1.0,
            reasoning_effort="medium",
        ),
    ]

    pipeline = PdfExtractionPipeline(
        converter=converter,
        chunker=chunker,
        refiners=refiners,
    )

    for source_id, source_info in GUIDELINES.items():
        pdf_path = source_info["path"]
        source_name = source_info["source_name"]
        extraction_result = pipeline.process_pdf(
            pdf_path=pdf_path,
            source_name=source_name,
            source_id=source_id,
            verbose=True,
        )
        extraction_result.save_to_json(f"../outputs/guidelines/{source_id}.json")
        print()
        extraction_result.print()
        print()
        print()
        print()


if __name__ == "__main__":
    main()
