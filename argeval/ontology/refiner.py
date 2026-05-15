"""Components for refining treatment ontologies extracted from medical guideline documents."""

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

from .types import (
    Treatment,
    TreatmentWithReferences,
    TreatmentOntology,
    TreatmentRefinementResponse,
    build_flattened_variant_hierarchy,
)
from .prompts import TreatmentRefinerPromptBuilder
from ..utils import ReasoningEffort, TokenUsage, call_llm, parse_llm_json_response


class TreatmentRefiner:
    """Refines treatment ontologies to improve structure and remove artifacts."""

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
        Initialize treatment refiner.

        Args:
            model_id: Model ID to use for refinement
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
        self.prompt_builder = TreatmentRefinerPromptBuilder()

    def refine(
        self,
        treatment_ontology: TreatmentOntology,
        medicine_field: str = "oncology",
        condition_name_full: str = "glioblastoma (GBM)",
        verbose: bool = False,
    ) -> TreatmentOntology:
        """
        Refine a treatment ontology to improve structure and remove artifacts.
        Processes each root treatment and its variants iteratively.

        Args:
            treatment_ontology: The treatment ontology to refine
            medicine_field: Medical field relevant to the treatments (e.g., oncology)
            condition_name_full: Full name of the medical condition
            verbose: Whether to print progress information

        Returns:
            Refined TreatmentOntology with improved ontology structure
        """
        if verbose:
            print(f"\n{'=' * 80}")
            print("Treatment ontology refinement")
            print(f"{'=' * 80}")
            print(f"Initial treatments: {treatment_ontology.total_treatments}")

        token_usage = TokenUsage()

        generic_treatments, _ = build_flattened_variant_hierarchy(
            treatment_ontology.treatments
        )

        if verbose:
            print(f"Root treatments to process: {len(generic_treatments)}")

        # Process each root treatment iteratively
        current_result = treatment_ontology
        for idx, root_treatment_ref in enumerate(generic_treatments, 1):
            root_id = root_treatment_ref.treatment.id
            root_name = root_treatment_ref.treatment.name

            if verbose:
                print(f"\n{'-' * 80}")
                print(
                    f"Processing root {idx}/{len(generic_treatments)}: {root_name} (ID: {root_id})"
                )
                print(f"{'-' * 80}")

            # Generate subtree string representation
            subtree_string = current_result.get_treatment_subtree_string(
                root_id, include_variant_descriptions=True
            )

            # Create refinement prompt
            prompt = self.prompt_builder.build(
                treatment_subtree_string=subtree_string,
                medicine_field=medicine_field,
                condition_name_full=condition_name_full,
            )

            # Call LLM to get refinement suggestions
            if verbose:
                print("Calling LLM for refinement analysis...")

            response, usage = self._call_llm_with_retry(prompt, verbose=False)
            token_usage += usage

            if verbose:
                print("Refinement suggestions received:")
                print(f"  - Treatments to remove: {len(response.treatments_to_remove)}")
                print(f"  - Treatments to refine: {len(response.refined_treatments)}")

            # Apply refinements if any were suggested
            if response.treatments_to_remove or response.refined_treatments:
                current_result = self._postprocess_refinements(
                    current_result, response, verbose=verbose
                )
            elif verbose:
                print("  No refinements needed for this treatment.")

        if verbose:
            print(f"\n{'=' * 80}")
            print("Refinement complete")
            print(f"{'=' * 80}")
            print(f"Final treatments: {current_result.total_treatments}")
            print(
                f"Change: {current_result.total_treatments - treatment_ontology.total_treatments:+d}"
            )

        # Add the accumulated token usage from this refinement pass
        current_result.token_usage += token_usage
        return current_result

    def _postprocess_refinements(
        self,
        original_result: TreatmentOntology,
        refinement_response: TreatmentRefinementResponse,
        verbose: bool = False,
    ) -> TreatmentOntology:
        """
        Apply refinement suggestions to create a new mining result.
        Simplified version that only handles merging and removal.

        Args:
            original_result: Original mining result
            refinement_response: LLM refinement suggestions
            verbose: Whether to print detailed progress

        Returns:
            New refined MiningResult
        """
        # Create mapping from treatment ID to TreatmentWithReferences
        treatment_map = {t.treatment.id: t for t in original_result.treatments}

        # Track which treatments have been processed
        processed_ids = set()
        refined_treatments = []

        # Track ID remapping for merged treatments
        # Maps old ID -> new canonical ID
        id_remapping: dict[str, str] = {}

        # Step 1: Process merged treatments
        if verbose and refinement_response.refined_treatments:
            print("\nRefining treatments:")
        for refined in refinement_response.refined_treatments:
            # Validate all treatment IDs exist
            missing_ids = [
                tid
                for tid in refined.original_treatment_ids
                if tid not in treatment_map
            ]
            if missing_ids:
                print(
                    f"WARNING: Refined treatment references non-existent IDs: {missing_ids}. Skipping."
                )
                continue

            # Get all treatments to merge
            treatments_to_merge = [
                treatment_map[tid] for tid in refined.original_treatment_ids
            ]

            # Merge the treatments (without changing hierarchy)
            merged = self._merge_treatments(
                treatments_to_merge,
                new_name=refined.new_name,
                new_description=refined.description,
            )

            refined_treatments.append(merged)
            processed_ids.update(refined.original_treatment_ids)

            # Track ID remapping if this is a merge (multiple IDs -> one ID)
            if len(refined.original_treatment_ids) > 1:
                canonical_id = refined.original_treatment_ids[0]
                for old_id in refined.original_treatment_ids[1:]:
                    id_remapping[old_id] = canonical_id

            if verbose:
                if len(refined.original_treatment_ids) > 1:
                    print(
                        f"  ∪ Merged {len(refined.original_treatment_ids)} treatments into '{refined.new_name}' ({', '.join(refined.original_treatment_ids)})"
                    )
                else:
                    print(f"  ✓ Updated '{refined.new_name}'")

        # Step 2: Add all remaining treatments that weren't processed or removed
        treatments_to_remove = set(refinement_response.treatments_to_remove)
        if verbose and treatments_to_remove:
            print("\nRemoving treatments:")
        for treatment_id, treatment_ref in treatment_map.items():
            if treatment_id in processed_ids:
                continue
            if treatment_id in treatments_to_remove:
                if verbose:
                    print(f"  - {treatment_ref.treatment.name} (ID: {treatment_id})")
                continue
            refined_treatments.append(treatment_ref)

        # Step 3: Remap any is_variant_of references that point to merged IDs
        if id_remapping:
            if verbose:
                print(f"\nRemapping {len(id_remapping)} merged treatment IDs...")
            refined_treatments = self._remap_variant_ids(
                refined_treatments, id_remapping, verbose=verbose
            )

        # Step 4: Remove treatments that are variants of removed parents
        all_valid_ids = {t.treatment.id for t in refined_treatments}
        refined_treatments = self._remove_orphaned_treatments(
            refined_treatments, all_valid_ids, verbose=verbose
        )

        # Step 5: Update parent references to be supersets of children
        refined_treatments = self._update_parent_references(refined_treatments)

        # Step 6: Sort all references
        for treatment_ref in refined_treatments:
            treatment_ref.references.sort(key=lambda r: (r.guideline_id, r.chunk_id))

        # Preserve token usage from original result
        return TreatmentOntology(
            treatments=refined_treatments, token_usage=original_result.token_usage
        )

    def _merge_treatments(
        self,
        treatments: list[TreatmentWithReferences],
        new_name: str,
        new_description: str | None,
    ) -> TreatmentWithReferences:
        """
        Merge multiple treatments into one, preserving hierarchy relationships.

        Args:
            treatments: List of treatments to merge
            new_name: Name for the merged treatment
            new_description: Description for the merged treatment (if None, combine existing)

        Returns:
            Merged TreatmentWithReferences
        """
        if len(treatments) == 0:
            raise ValueError("Cannot merge empty list of treatments")

        # Use the first treatment's ID and hierarchy as the base
        base_treatment = treatments[0].treatment
        merged_id = base_treatment.id
        is_variant_of = base_treatment.is_variant_of.copy()

        # Combine all aliases (deduplicated)
        all_aliases = set()
        for t in treatments:
            all_aliases.update(t.treatment.aliases)
            # Add the original names as aliases (except for the new name)
            if t.treatment.name.lower() != new_name.lower():
                all_aliases.add(t.treatment.name)

        # Remove the new name from aliases if present
        all_aliases.discard(new_name)

        # Determine description
        if new_description is not None:
            description = new_description
        else:
            description = treatments[0].treatment.description

        # Combine all references (deduplicated)
        all_references = []
        seen_refs = set()
        for t in treatments:
            for ref in t.references:
                ref_key = (ref.guideline_id, ref.chunk_id)
                if ref_key not in seen_refs:
                    all_references.append(ref)
                    seen_refs.add(ref_key)

        # Create merged treatment
        merged_treatment = Treatment(
            id=merged_id,
            name=new_name,
            description=description,
            aliases=sorted(list(all_aliases)),
            is_variant_of=is_variant_of,
        )

        return TreatmentWithReferences(
            treatment=merged_treatment,
            references=all_references,
        )

    def _update_parent_references(
        self, treatments: list[TreatmentWithReferences]
    ) -> list[TreatmentWithReferences]:
        """
        Ensure parent treatments have references that are supersets of their children.

        Args:
            treatments: List of treatments with references

        Returns:
            Updated list with parent references expanded
        """
        # Create mapping for quick lookup
        treatment_map = {t.treatment.id: t for t in treatments}

        # For each treatment, propagate its references to all its parents
        for treatment_ref in treatments:
            if not treatment_ref.treatment.is_variant_of:
                continue

            # Get all references from this treatment
            references = treatment_ref.references

            # Propagate to all parents (direct and indirect)
            parents_to_check = list(treatment_ref.treatment.is_variant_of)
            visited = set()

            while parents_to_check:
                parent_id = parents_to_check.pop(0)
                if parent_id in visited or parent_id not in treatment_map:
                    continue
                visited.add(parent_id)

                parent = treatment_map[parent_id]

                # Add this treatment's references to the parent
                existing_ref_keys = {
                    (r.guideline_id, r.chunk_id) for r in parent.references
                }
                for ref in references:
                    ref_key = (ref.guideline_id, ref.chunk_id)
                    if ref_key not in existing_ref_keys:
                        parent.references.append(ref)
                        existing_ref_keys.add(ref_key)

                # Continue to grandparents
                if parent.treatment.is_variant_of:
                    parents_to_check.extend(parent.treatment.is_variant_of)

        return treatments

    def _remap_variant_ids(
        self,
        treatments: list[TreatmentWithReferences],
        id_remapping: dict[str, str],
        verbose: bool = False,
    ) -> list[TreatmentWithReferences]:
        """
        Remap is_variant_of IDs that point to merged treatments.

        Args:
            treatments: List of treatments to update
            id_remapping: Mapping from old (merged) ID to new canonical ID
            verbose: Whether to print detailed progress

        Returns:
            Updated list of treatments with remapped IDs
        """
        remapping_count = 0
        for treatment_ref in treatments:
            if not treatment_ref.treatment.is_variant_of:
                continue

            # Remap any parent IDs that were merged
            new_parent_ids = []
            remapped_for_this_treatment = False
            for parent_id in treatment_ref.treatment.is_variant_of:
                if parent_id in id_remapping:
                    new_id = id_remapping[parent_id]
                    new_parent_ids.append(new_id)
                    remapped_for_this_treatment = True
                else:
                    new_parent_ids.append(parent_id)

            # Deduplicate in case multiple old IDs map to the same new ID
            if remapped_for_this_treatment:
                treatment_ref.treatment.is_variant_of = list(set(new_parent_ids))
                remapping_count += 1

        if verbose and remapping_count > 0:
            print(f"  Updated {remapping_count} treatment(s) with remapped parent IDs")

        return treatments

    def _remove_orphaned_treatments(
        self,
        treatments: list[TreatmentWithReferences],
        valid_ids: set[str],
        verbose: bool = False,
    ) -> list[TreatmentWithReferences]:
        """
        Remove treatments that are variants of removed parents.

        Args:
            treatments: List of treatments to check
            valid_ids: Set of all valid treatment IDs
            verbose: Whether to print detailed progress

        Returns:
            Filtered list of treatments
        """
        filtered_treatments = []
        removed_count = 0

        for treatment_ref in treatments:
            if not treatment_ref.treatment.is_variant_of:
                # Treatment has no parents, keep it
                filtered_treatments.append(treatment_ref)
                continue

            # Check if any parent is valid
            valid_parents = [
                parent_id
                for parent_id in treatment_ref.treatment.is_variant_of
                if parent_id in valid_ids
            ]

            if valid_parents:
                # At least one parent is valid, update to only valid parents
                if len(valid_parents) < len(treatment_ref.treatment.is_variant_of):
                    removed_parent_ids = set(
                        treatment_ref.treatment.is_variant_of
                    ) - set(valid_parents)
                    if verbose:
                        print(
                            f"  Removed invalid parent references from '{treatment_ref.treatment.name}': {removed_parent_ids}"
                        )
                treatment_ref.treatment.is_variant_of = valid_parents
                filtered_treatments.append(treatment_ref)
            else:
                # All parents are invalid, remove this treatment
                if verbose:
                    print(
                        f"  - Removed orphaned treatment '{treatment_ref.treatment.name}' (all parents removed)"
                    )
                removed_count += 1

        if verbose and removed_count > 0:
            print(f"  Total orphaned treatments removed: {removed_count}")

        return filtered_treatments

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _call_llm_with_retry(
        self, prompt: str, verbose: bool = False
    ) -> tuple[TreatmentRefinementResponse, TokenUsage]:
        """
        Call LLM API with retry logic.

        Args:
            prompt: The prompt to send to the LLM
            verbose: Whether to print LLM reasoning

        Returns:
            Tuple of (parsed treatment refinement response, token usage)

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
            response_text, TreatmentRefinementResponse
        ), token_usage
