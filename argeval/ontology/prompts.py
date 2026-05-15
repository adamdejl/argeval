"""Prompt construction logic for treatment mining."""

from typing import override

from .types import Treatment, build_flattened_variant_hierarchy
from ..utils.prompt_builder import PromptBuilder


class TreatmentMiningPromptBuilder(PromptBuilder):
    """Builds prompts for treatment mining tasks."""

    @override
    def build(
        self,
        chunk_text: str,
        existing_treatments: list[Treatment],
        medicine_field: str = "oncology",
        condition_name_full: str = "glioblastoma (GBM)",
        condition_name_short: str = "GBM",
    ) -> str:
        """
        Create a prompt for mining treatment options from a chunk.

        Args:
            chunk_text: The text chunk to analyze
            existing_treatments: List of treatments discovered so far
            medicine_field: Medical field relevant to the treatments (e.g., oncology)
            condition_name_full: Full name of the medical condition
            condition_name_short: Short name or abbreviation of the medical condition

        Returns:
            Formatted prompt string
        """
        prompt = f"""You are an expert {medicine_field} medical knowledge analyst. Your task is to identify and extract treatment options for {condition_name_full} from medical guideline text chunks.

# Instructions

1. **Analyze the chunk:** Carefully read the provided text chunk and identify ALL treatment options for {condition_name_short} mentioned in it. Focus on:
   - Specific therapeutic interventions (e.g., pharmaceutical drugs, surgical procedures, supportive care measures)
   - Different variants of the same treatment (e.g., substantially different doses should be treated as separate treatments)
   - Combination therapies, which should be treated as distinct treatments from their individual components
   - Both standard-of-care treatments and investigational/alternative approaches, including those that are explicitly advised against or considered ineffective

2. **Compare with existing treatments:** You will be provided with a list of treatments already discovered from previous chunks. For each treatment you identify:
   - Check if it matches an existing treatment (even if it is referred to by a different name or abbreviation in this chunk).
   - If it's a specific variant of a more general treatment (e.g., "Radiotherapy 50.4 Gy in 28 fractions" is a variant of "Radiotherapy", while "Temozolomide and radiotherapy combination" is a variant of both "Temozolomide" and "Radiotherapy"), mark it as such using the `is_variant_of` field.
   - If you encounter a specific variant and the generic parent treatment doesn't exist yet, create BOTH the generic treatment and the variant, starting with the generic parent treatment first. Link the variant to the parent you created using the `is_variant_of` field.
   - If it's truly novel and not a variant, add it to the `new_treatments` list.
   - If it matches an existing treatment, include its ID in `mentioned_previous_treatments` with any aliases found in this chunk (see below).

3. **Identify all mentioned treatments:** For each *previously known* (i.e., not new) treatment or treatment variant mentioned in this chunk:
   - Add the exact ID from the existing treatments list to `mentioned_previous_treatments`.
   - List any new aliases you discovered for that treatment in this chunk.

4. **Avoid duplicates:** Be careful to avoid creating duplicate entries. Treatments that differ only in slight wording variations (e.g., using an abbreviation instead of the full name) should be considered the same treatment. However, treatments that substantially differ in dosage, combination or schedule should be considered different treatments.

5. **Provide identifiers and descriptions:** For each new treatment, include a short, unique identifier (ID) to make it easier to reference when processing future chunks. Use lowercase letters, numbers, dots and underscores only (for example, you could use "ibuprofen_400mg" for a 400mg dose of ibuprofen or "radiotherapy_50.4Gy_28f" for "Radiotherapy 50.4 Gy in 28 fractions (1.8 Gy per fraction)"). Also provide a name and a brief but informative description that captures what the treatment involves and its key characteristics (e.g., dose, schedule, combination) to the extent that this information is available in the chunk. Note that all of these fields should exclusively focus on the characteristics of the treatment itself, and should NOT include any information on how it should be used, its efficacy, or other similar details.

# Previously Discovered Treatments
"""

        if existing_treatments:
            prompt += (
                "The following treatments have been discovered in previous chunks:\n\n"
            )

            # Build flattened hierarchy using utility function
            generic_treatments, variants_by_root_parent = (
                build_flattened_variant_hierarchy(existing_treatments)
            )

            counter = 1
            for treatment in generic_treatments:
                prompt += f"{counter}. **{treatment.name}** (ID: `{treatment.id}`)\n"
                prompt += f"   Description: {treatment.description}\n"

                # Show all variants under this treatment (flattened hierarchy)
                if treatment.id in variants_by_root_parent:
                    prompt += "   Variants:\n"
                    for variant in variants_by_root_parent[treatment.id]:
                        prompt += f"      - {variant.name} (ID: `{variant.id}`)\n"

                counter += 1
        else:
            prompt += "No treatments have been discovered yet. This is the first chunk being analyzed.\n"

        prompt += f"""
# Text Chunk to Analyze
```
{chunk_text}
```

# Important Reminders
1. Only add treatments to `new_treatments` if they are truly novel and not already in the existing list. If a new treatment is a specific variant of another treatment (e.g., "Radiotherapy 50.4 Gy in 28 fractions") you should:
  - Create the generic parent treatment(s) first if they don't exist (e.g., "Radiotherapy")
  - Create the specific variant and link it to the parent(s) via `is_variant_of`
2. Use `mentioned_previous_treatments` to list ALL previously known treatments and treatment variants referenced in the chunk, coupling each with its newly discovered aliases (if any).
3. In `mentioned_previous_treatments`, use the exact IDs from the existing treatments list for known treatments. Note that using any IDs that do not explicitly appear in the existing treatments list will result in errors.
4. Distinguish between treatment variants (different doses, schedules, combinations) and correctly link them to their parent treatments.
5. Treat aliases as alternative names for the SAME treatment, not different treatments.
6. If the chunk contains no treatment information, return empty lists for all fields.
7. List ALL aliases found in this text chunk for the treatment. Do not worry about duplicates in the aliases list, as they will be handled during post-processing.

# Output Format

Respond ONLY with a valid JSON object following this structure. Use the `reasoning` field to think through your analysis step-by-step.

```json
{{
  "reasoning": "Step-by-step analysis of the chunk, identifying treatments and comparing with existing list...",
  "new_treatments": [
    {{
      "id": "treatment_id",
      "name": "Primary name of the treatment (use the most specific medical term)",
      "description": "Brief description of the treatment and its key characteristics as found in the chunk. Do NOT include information on how it should be used, its efficacy, or other similar details.",
      "aliases": ["Alternative name 1", "Abbreviation", ...],
      "is_variant_of": ["parent_treatment_id", "another_parent_id"]
    }}
  ],
  "mentioned_previous_treatments": [
    {{
      "treatment_id": "ID from Previously Discovered Treatments list",
      "aliases_found": ["Alias found in this chunk", "Another alias"]
    }},
    {{
      "treatment_id": "another_id",
      "aliases_found": []
    }}
  ]
}}
```"""

        return prompt


class TreatmentRefinerPromptBuilder(PromptBuilder):
    """Builds prompts for treatment ontology refinement tasks."""

    @override
    def build(
        self,
        treatment_subtree_string: str,
        medicine_field: str = "oncology",
        condition_name_full: str = "glioblastoma (GBM)",
    ) -> str:
        """
        Create a prompt for refining a single treatment and its variants.

        Args:
            treatment_subtree_string: String representation of the treatment subtree to refine
            medicine_field: Medical field relevant to the treatments (e.g., oncology)
            condition_name_full: Full name of the medical condition

        Returns:
            Formatted prompt string
        """
        prompt = f"""You are an expert data processing AI specializing in {medicine_field}. Your task is to clean up a single treatment and its variants from a {condition_name_full} treatment ontology..

# Background
The treatment ontology has been extracted by processing multiple medical guideline documents chunk by chunk. While the extraction process achieved high recall, it may have resulted in:
- Duplicate variant entries describing the exact same clinical intervention using slightly different wording.
- Non-treatment entities (diagnostics, imaging) that need to be removed.

# Your Task
Analyze the provided treatment and its variants (if any), then output a JSON object containing the necessary refinement operations. Your **primary priority** is to identify and merge duplicate treatment variants that describe the same intervention.

1. **Merge Duplicate Variants (Primary Priority)**:
   - Exhaustively review all variants to identify entries that describe the same clinical intervention. Use the following duplicate categories to guide your merging:
     - Clinical Equivalence: Merge doses and schedules that are highly similar and represent the same standard of care.
     - Resolution Consolidation: Merge more generally described variants into "specific" variants if the target specific variant is the only logical clinical application.
     - Protocol Redundancy: Merge specific drug doses into the named regimen if they describe the same standard protocol.
     - Linguistic and Ordering Variations: Merge entries that only differ in word order, acronyms, or medical synonyms.
   - When merging, choose the most comprehensive and accurate name.
   - Define these operations in the `refined_treatments` list.
   - Due to the high priority of this task, you should dedicate a significant portion of your analysis to exhaustively reviewing the different treatments and attempting to identify potential sets of duplicates.

2. **Remove Non-Treatments**: 
   - Identify entities that are purely diagnostic without therapeutic effect.
   - List their IDs in `treatments_to_remove`.

# Important Rules and Guidelines

**1. Merging Logic**
To merge treatments, list multiple IDs in `original_treatment_ids`.
- The system will retain the **first ID** in the list as the surviving identifier.
- The aliases and metadata from all merged IDs will be automatically consolidated.
- Note that you can merge more than two entries at once if they all describe the same treatment.

**2. Granularity & Preservation**
- **Do NOT merge** dosing schedules with clinically meaningful differences (e.g., "Temozolomide Daily" vs "Temozolomide 5-day schedule").
- **DO merge** treatments that are essentially the same but differ only in wording or clinically insignificant details.
- **Do NOT remove** treatments just because they are experimental or advised against in clinical guidelines.

# Treatment and Variants to Analyze
(Note: IDs are provided in parentheses. Use these EXACT IDs in your output.)

{treatment_subtree_string}

# Output Format
Respond ONLY with a valid JSON object following this structure.

```json
{{
  "reasoning": "Step-by-step analysis of potential duplicates and non-treatments, examining variants carefully...",
  "treatments_to_remove": [
    "id_of_non_treatment"
  ],
  "refined_treatments": [
    {{
      "new_name": "Canonical name",
      "original_treatment_ids": ["existing_id_1", "id_of_duplicate_1", "id_of_duplicate_2"],
      "description": "Updated description (or null to keep original)"
    }}
  ]
}}
```"""

        return prompt
