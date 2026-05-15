"""Data models for treatment options mining."""

from collections import defaultdict
import json
from pathlib import Path

from pydantic import BaseModel, Field

from ..utils import TokenUsage


class Treatment(BaseModel):
    """Represents a treatment option for GBM."""

    id: str = Field(
        ...,
        description="Short, unique identifier for the treatment (e.g., TMZ, RT, TMZ_RT)",
    )
    name: str = Field(..., description="Primary name of the treatment")
    description: str = Field(
        ...,
        description="Brief description of the treatment and its key characteristics",
    )
    aliases: list[str] = Field(
        default_factory=list,
        description="Alternative names or abbreviations for this treatment",
    )
    is_variant_of: list[str] = Field(
        default_factory=list,
        description="List of treatment IDs that this treatment is a variant of (e.g., specific protocol is variant of generic treatment)",
    )


class TreatmentMention(BaseModel):
    """Represents a treatment mentioned in a chunk with any newly discovered aliases."""

    treatment_id: str = Field(
        ...,
        description="Unique identifier of the treatment (from existing list)",
    )
    aliases_found: list[str] = Field(
        default_factory=list,
        description="Aliases for this treatment found in this chunk",
    )


class ChunkAnalysisResponse(BaseModel):
    """Pydantic model for LLM response when analyzing a single chunk."""

    reasoning: str = Field(
        ..., description="Reasoning about the treatments found in the chunk"
    )
    new_treatments: list[Treatment] = Field(
        default_factory=list,
        description="New treatments discovered in this chunk that weren't in the existing list",
    )
    mentioned_previous_treatments: list[TreatmentMention] = Field(
        default_factory=list,
        description="Previously identified treatments mentioned in this chunk with any new aliases found",
    )


class TreatmentReference(BaseModel):
    """Reference to where a treatment is mentioned."""

    guideline_id: str = Field(..., description="ID of the guideline document")
    guideline_name: str = Field(..., description="Name of the guideline document")
    chunk_id: int = Field(..., description="ID of the chunk within the guideline")


class TreatmentWithReferences(BaseModel):
    """Treatment option with references to where it's mentioned."""

    treatment: Treatment
    references: list[TreatmentReference] = Field(
        default_factory=list, description="List of chunks that mention this treatment"
    )

    @property
    def total_mentions(self) -> int:
        """Total number of times this treatment is mentioned."""
        return len(self.references)

    @property
    def references_by_guideline(self) -> dict[str, list[int]]:
        """Get references grouped by guideline."""
        guideline_refs: dict[str, list[int]] = defaultdict(list)
        for ref in self.references:
            guideline_refs[ref.guideline_id].append(ref.chunk_id)
        return guideline_refs


class RefinedTreatment(BaseModel):
    """Represents a refined treatment with potential merging."""

    new_name: str = Field(
        ..., description="Canonical name for the treatment (potentially updated)"
    )
    original_treatment_ids: list[str] = Field(
        ...,
        description="List of treatment IDs to merge into this treatment (at least one)",
    )
    description: str | None = Field(
        default=None,
        description="Updated description (if None, will use existing or merge descriptions)",
    )


class TreatmentRefinementResponse(BaseModel):
    """Response from LLM for treatment ontology refinement of a single treatment subtree."""

    reasoning: str = Field(
        ..., description="Detailed reasoning about the refinements performed"
    )
    treatments_to_remove: list[str] = Field(
        default_factory=list,
        description="IDs of treatments to remove (e.g., diagnostic methods, non-treatments)",
    )
    refined_treatments: list[RefinedTreatment] = Field(
        default_factory=list,
        description="Treatments to refine (merge or rename)",
    )


class TreatmentOntology(BaseModel):
    """Result of the treatment mining process."""

    treatments: list[TreatmentWithReferences] = Field(
        default_factory=list, description="All discovered treatments with references"
    )
    token_usage: TokenUsage = Field(
        default_factory=TokenUsage,
        description="Token usage information from LLM calls during mining",
    )

    @property
    def total_treatments(self) -> int:
        """Total number of unique treatments discovered."""
        return len(self.treatments)

    @property
    def total_mentions(self) -> int:
        """Total number of treatment mentions across all chunks."""
        return sum(t.total_mentions for t in self.treatments)

    def get_treatment_by_name(self, name: str) -> TreatmentWithReferences | None:
        """
        Find a treatment by its name or alias.

        Args:
            name: Treatment name or alias to search for

        Returns:
            TreatmentWithReferences if found, None otherwise
        """
        name_lower = name.lower()
        for treatment_ref in self.treatments:
            if treatment_ref.treatment.name.lower() == name_lower:
                return treatment_ref
            if any(
                alias.lower() == name_lower for alias in treatment_ref.treatment.aliases
            ):
                return treatment_ref
        return None

    def get_treatment_by_id(self, treatment_id: str) -> TreatmentWithReferences | None:
        """
        Find a treatment by its unique identifier.

        Args:
            treatment_id: Treatment ID to search for

        Returns:
            TreatmentWithReferences if found, None otherwise
        """
        for treatment_ref in self.treatments:
            if treatment_ref.treatment.id == treatment_id:
                return treatment_ref
        return None

    def save_to_json(self, output_path: str | Path):
        """
        Save mining result to a JSON file.

        Args:
            output_path: Path to save the JSON file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.model_dump(), f, indent=2, ensure_ascii=False)

    def get_treatment_subtree_string(
        self,
        root_treatment_id: str,
        include_variant_descriptions: bool = True,
    ) -> str:
        """
        Generate a string summary for a single treatment and its variants.

        Args:
            root_treatment_id: ID of the root treatment
            include_variant_descriptions: Whether to include variant descriptions

        Returns:
            Formatted string representation of the treatment subtree
        """
        # Find the root treatment
        root_ref = self.get_treatment_by_id(root_treatment_id)
        if not root_ref:
            return f"Treatment with ID '{root_treatment_id}' not found."

        lines = []
        t = root_ref.treatment

        # Root treatment header
        lines.append(f"{t.name} (ID: {t.id})")
        lines.append(f"Description: {t.description}")

        # Find all variants of this root
        treatment_map = {tr.treatment.id: tr.treatment for tr in self.treatments}
        variants = [
            tr
            for tr in self.treatments
            if root_treatment_id in get_all_root_parents(tr.treatment.id, treatment_map)
            and tr.treatment.id != root_treatment_id
        ]

        # Show variants
        if variants:
            lines.append(f"\nVariants ({len(variants)}):")
            for idx, variant_ref in enumerate(variants, 1):
                v = variant_ref.treatment
                lines.append(f"  {idx}. {v.name} (ID: {v.id})")
                if include_variant_descriptions:
                    lines.append(f"     Description: {v.description}")
        else:
            lines.append("\nThis entity doesn't have any variants.")

        return "\n".join(lines)

    def to_string(
        self, include_mentions: bool = True, include_variant_relations: bool = True
    ) -> str:
        """Generate a string summary of the mining results."""
        lines = []
        lines.append("=" * 80)
        lines.append("TREATMENT MINING SUMMARY")
        lines.append("=" * 80)
        lines.append(f"\nTotal unique treatments: {self.total_treatments}")
        if include_mentions:
            lines.append(f"Total mentions: {self.total_mentions}")

        if self.treatments:
            lines.append(f"\n{'=' * 80}")
            lines.append("Discovered treatments")
            lines.append("=" * 80)

            # Build flattened hierarchy using utility function
            generic_treatments, variants_by_root_parent = (
                build_flattened_variant_hierarchy(self.treatments)
            )

            counter = 1
            for treatment_ref in generic_treatments:
                t = treatment_ref.treatment
                lines.append(f"\n{counter}. {t.name} (ID: {t.id})")
                lines.append(f"   Description: {t.description}")
                if t.aliases:
                    lines.append(f"   Aliases: {', '.join(t.aliases)}")

                if include_mentions:
                    lines.append(f"   Mentions: {treatment_ref.total_mentions}")

                    # Group references by guideline
                    guideline_refs: dict[str, list[int]] = {}
                    for ref in treatment_ref.references:
                        if ref.guideline_name not in guideline_refs:
                            guideline_refs[ref.guideline_name] = []
                        guideline_refs[ref.guideline_name].append(ref.chunk_id)

                    lines.append("   Referenced in:")
                    for guideline_name, chunk_ids in guideline_refs.items():
                        lines.append(
                            f"     - {guideline_name}: chunks {sorted(chunk_ids)}"
                        )

                # Show all variants under this treatment (flattened hierarchy)
                if t.id in variants_by_root_parent:
                    lines.append("\n   Variants:")
                    for idx, variant_ref in enumerate(variants_by_root_parent[t.id], 1):
                        v = variant_ref.treatment
                        variant_info = f"     {counter}.{idx}. {v.name} (ID: {v.id})"
                        variant_details = (
                            " - "
                            if include_mentions or include_variant_relations
                            else ""
                        )

                        if include_mentions:
                            variant_details += f"{variant_ref.total_mentions} mentions"

                        if include_variant_relations and v.is_variant_of:
                            if include_mentions:
                                variant_details += ", "
                            parent_list = ", ".join(v.is_variant_of)
                            variant_details += f"variant of [{parent_list}]"

                        lines.append(variant_info + variant_details)

                counter += 1

        return "\n".join(lines)

    def print(
        self, include_mentions: bool = True, include_variant_relations: bool = True
    ):
        """Print a summary of the mining results."""
        print(self.to_string(include_mentions, include_variant_relations))


def get_all_root_parents(
    treatment_id: str,
    treatment_map: dict[str, Treatment],
    visited: set[str] | None = None,
) -> set[str]:
    """
    Get all root parent IDs for a treatment, handling transitive relationships.

    For example, if A is a variant of B, and B is a variant of C, this returns {C}.
    If A is a variant of both B and D, where B is a variant of C, this returns {C, D}.

    Args:
        treatment_id: The treatment ID to find root parents for
        treatment_map: Mapping from treatment ID to Treatment object
        visited: Set of already visited treatment IDs (for cycle detection)

    Returns:
        Set of root parent IDs (treatments with no parents themselves)
    """
    if visited is None:
        visited = set()

    # Avoid infinite loops
    if treatment_id in visited:
        return set()
    visited.add(treatment_id)

    treatment = treatment_map[treatment_id]
    if not treatment.is_variant_of:
        # This is a root treatment
        return {treatment_id}

    # Recursively find root parents
    root_parents = set()
    for parent_id in treatment.is_variant_of:
        root_parents.update(get_all_root_parents(parent_id, treatment_map, visited))

    return root_parents


def build_flattened_variant_hierarchy[T: Treatment | TreatmentWithReferences](
    treatments: list[T],
) -> tuple[list[T], dict[str, list[T]]]:
    """
    Build a flattened variant hierarchy from a list of treatments.

    This handles transitive relationships: if A is a variant of B, and B is a variant
    of C, both A and B will appear under C in the returned mapping.

    Can work with either Treatment objects directly or TreatmentWithReferences wrappers.

    Args:
        treatments: List of treatments (with or without references)

    Returns:
        Tuple of (generic_treatments, variants_by_root_parent) where:
        - generic_treatments: List of treatments with no parents
        - variants_by_root_parent: Dict mapping root parent ID to list of all its variants
    """

    # Helper to extract Treatment from either Treatment or TreatmentWithReferences
    def get_treatment(item: T) -> Treatment:
        return item.treatment if isinstance(item, TreatmentWithReferences) else item

    # Create treatment map for quick lookup
    treatment_map = {get_treatment(t).id: get_treatment(t) for t in treatments}

    # Separate generic treatments from variants
    generic_treatments = [t for t in treatments if not get_treatment(t).is_variant_of]
    all_variant_treatments = [t for t in treatments if get_treatment(t).is_variant_of]

    # Create mapping from root parent ID to all variants, flattening the hierarchy
    variants_by_root_parent: dict[str, list[T]] = defaultdict(list)
    for variant in all_variant_treatments:
        root_parent_ids = get_all_root_parents(get_treatment(variant).id, treatment_map)
        for root_id in root_parent_ids:
            if root_id != get_treatment(variant).id:
                # Only add if not already present (avoid duplicates)
                if variant not in variants_by_root_parent[root_id]:
                    variants_by_root_parent[root_id].append(variant)

    return generic_treatments, variants_by_root_parent
