"""Prompt construction logic for LLM-based chunk refinement."""

from typing import override

from .types import Chunk
from ..utils.prompt_builder import PromptBuilder


class OcrRefinementPromptBuilder(PromptBuilder):
    """Builds prompts for OCR refinement tasks."""

    @override
    def build(self, chunks_to_refine: list[Chunk], context_chunks: list[Chunk]) -> str:
        """
        Create a prompt for OCR refinement of document chunks.

        Args:
            chunks_to_refine: Primary chunks to be refined
            context_chunks: Secondary chunks providing context

        Returns:
            Formatted prompt string
        """
        prompt = """You are an expert text processing AI. Your task is to refine raw document chunks from OCR into semantic chunks for a RAG database.

# Instructions

1. **Ensure content fidelity:**
    * The output should reflect the exact wording of the source document as closely as possible, subject only to the edits explicitly requested below.
    * In particular, **DO NOT** attempt to summarize, rewrite, or paraphrase the text of the chunks.

2. **Refine chunks to respect semantic boundaries:**
    * **Merge broken text:** The document parsing process may have resulted in incorrectly split text (e.g., sentences split mid-word, paragraphs separated by page breaks, or text separated by floating tables). You should make sure any such issues are fixed, resulting in clean, semantically separated chunks. Note that this might involve rearranging the text out of order (e.g., if a table separates two parts of a section, you should join the parts into a single chunk, and then output the table as a separate chunk). If a sentence or paragraph is cut off at the end of a chunk, you must merge the entire continuing semantic unit (e.g., the rest of the section) from the secondary chunk. Do not stop immediately after the sentence completes — merge any subsequent text in the secondary chunk that belongs to the same topic/section.
    * **Organise footnotes/tables/figures/bibliography:** Extract tables, figure captions, chart data and bibliography into their own dedicated chunks, separating them from standard text. Footnotes should ideally be moved towards the end of the chunk that references them.
    * **Isolate sections:** Keep distinct document sections separate. Note that headings may not be distinguished by any special formatting apart from a newline. However, the OCR process may also produce stray or superfluous headings. These should be ignored when merging text that was incorrectly split into multiple chunks.

3. **Correct OCR errors**:
    * Fix clear artifacts, such as misspellings, broken characters and random symbols.
    * Remove page numbers, running headers, and footers unless they contain important information not found elsewhere.
    * Move misplaced footnotes to the end of the chunk that references them.

4. **Produce structured output:**
    * After performing all the actions described above, you should produce an output in the format described at the end of this prompt.
    * The `refined_chunks` field should be populated with all the refined content from the primary input chunks. Secondary chunks act as a reservoir. If a primary chunk requires text from a secondary chunk to complete a section, you are authorized to pull as much text as needed from the secondary chunk to complete that semantic section. Only the content that strictly starts a new, unrelated section should be treated as the 'remainder'. Any such remainder text must be returned exactly in the `intermediate_chunks` list so that it can be processed in the next iteration of the refinement process. If a secondary chunk was partially merged into a primary chunk, return only the text that was *not* used. If it was merged in full, it should not be returned in `intermediate_chunks` at all. Finally, if a secondary chunk was not touched at all, return it in its entirety.
    * Each refined chunk should link to the IDs of all the raw chunks from which it draws its content in the `original_chunk_ids` field.

# Input Data

## Primary Chunks
These are the primary chunks that should be processed and outputted in `refined_chunks`.
"""

        for chunk in chunks_to_refine:
            prompt += f"\n### Primary Chunk {chunk.id} ({chunk.tokens} tokens):\n{chunk.text}\n"

        if context_chunks:
            prompt += """
## Secondary Chunks
These chunks only act as a source material for merging with the primary chunks where needed. Otherwise, they should not be processed at this time. Any unused content that has not been merged with one of the primary chunks (or the full original chunks if completely unused) must be returned as part of the `intermediate_chunks` field.
"""
            for chunk in context_chunks:
                prompt += f"\n### Secondary Chunk {chunk.id} ({chunk.tokens} tokens):\n{chunk.text}\n"

        prompt += """
# Procedure
Please follow the below procedure in your reasoning. When executing each step, please recall any instructions relevant to the step and ensure compliance to them.

1. Review all the primary chunks in order, explicitly identifying text at the end of these chunks that appears incomplete. Look for potential continuations of such text in the following chunks (including the secondary ones). If you find a continuation, the two associated chunks should be merged in full.
2. Decide on how the chunks should be refined, merged, or split to create semantically coherent units.
3. Look for any OCR errors or formatting issues that need correction.
4. Construct the structured JSON output as specified.

# Important Reminders
1. Never leave a clearly misplaced header, footer, footnote or table in the middle of otherwise contiguous text. Always isolate it into its own chunk or move it towards the end of the chunk that references it in case of footnotes.
2. Do your best to find continuation for incomplete text in a primary chunk (e.g., ending mid-sentence) by explicitly checking all the following chunks, including the secondary ones. Note that tables, figures or other floating elements may often interrupt the text flow, so it is important to inspect further chunks beyond these elements. Also remember to look past the initial content, which may be a stray OCR artifact (e.g., if each page starts with a header or ends with a footer). If you find a continuation, the two associated chunks should be merged in full.
3. Avoid returning the secondary chunks in the refined chunks unless you merged all their content into one or more of the primary chunks. Leave them as intermediate chunks instead.
4. Every single word in the secondary chunks must be accounted for. It must either be merged into a `refined_chunk` or returned verbatim in `intermediate_chunks`. Never drop text. If you merge the first half of a secondary chunk, you must calculate the exact split point and return the rest as the intermediate chunk.

# Output Format

Respond ONLY with a valid JSON object following the below structure. Use the `reasoning` field to think through the task and plan your work step-by-step, but make sure your thinking is to the point.

```json
{
  "reasoning": "Reasoning about the task and the steps to be performed.",
  "refined_chunks": [
    {
      "text": "The refined text content adhering to the original document...",
      "context_preamble": null,
      "original_chunk_ids": [1],
    },
    {
      "text": "The refined text content of the second chunk...",
      "context_preamble": "If the second chunk was split from the first chunk, any contextual details needed to understand it could be included here",
      "original_chunk_ids": [1],
    },
    ...
  ],
  "intermediate_chunks": [
    {
      "text": "The original unused content from a secondary chunk...",
      "original_chunk_id": 3
    },
    ...
  ]
}
```"""

        return prompt


class RelevancePromptBuilder(PromptBuilder):
    """Builds prompts for relevance assessment tasks."""

    @override
    def build(self, relevance_criteria: str, chunk: Chunk) -> str:
        """
        Create a prompt for assessing chunk relevance.

        Args:
            chunk: The chunk to assess

        Returns:
            Formatted prompt string
        """
        # Get the content type options as a formatted list
        prompt = f"""You are an expert content analyst. Your task is to determine the content type of an excerpt from a document and assess its relevance based on specific criteria.

# Relevance Criteria
Use the following criteria to evaluate the relevance of the chunk:
{relevance_criteria}

# Instructions

1. **Determine content type:** Classify the chunk into one of these categories:
   - "text": Regular prose, paragraphs, narrative content
   - "figure": Figure captions, image descriptions
   - "table": Tables, tabular data and table captions
   - "bibliography": References, citations, bibliography entries
   - "header": Page headers, running titles
   - "footer": Page footers, page numbers
   - "other": Any other type of content

2. **Assess relevance:** Based on the criteria above, assign a numerical relevance score from 0 to 10:
   - 0-2: Not relevant at all
   - 3-4: Minimally relevant
   - 5-6: Moderately relevant
   - 7-8: Highly relevant
   - 9-10: Extremely relevant

3. **Provide structured output:** Provide your assessment in the specified JSON format at the end of this prompt.

# Chunk to Evaluate
{chunk.text}

# Output Format

Respond ONLY with a valid JSON object following this structure:

```json
{{
  "reasoning": "Brief explanation of the content type classification and relevance score.",
  "content_type": "text",
  "relevance_score": 7
}}
```"""

        return prompt


GBM_RELEVANCE_CRITERIA = """
1. The chunk contains information that directly discusses one or more treatment options for glioblastoma (GBM, a type of grade IV glioma). Note that other information relating to GBM (e.g., diagnosis, symptoms, epidemiology etc.) and information that is only pertinent to other tumour types (e.g., lower grade gliomas/astrocytomas, etc.) is not relevant.
2. The content is relevant to the treatment of newly diagnosed GBM and is not primarily focused on recurrent GBM. Guidance on recurrent GBM should be considered out of scope.
3. The chunk provides information that directly helps with answering questions regarding GBM treatment. Chunks that provide only meta-level information (e.g., bibliography lists associated with GBM, conflict of interest statements or similar) are not relevant."""
