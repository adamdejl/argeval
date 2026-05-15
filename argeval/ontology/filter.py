"""Components for filtering treatment ontologies based on various criteria."""

from copy import deepcopy

from .types import TreatmentOntology


class TreatmentFilter:
    """Filters treatments based on various criteria."""

    def filter_by_guideline_mentions(
        self,
        treatment_ontology: TreatmentOntology,
        min_guidelines: int,
        verbose: bool = False,
    ) -> TreatmentOntology:
        """
        Filter out treatments not mentioned in at least min_guidelines different guidelines.

        Args:
            treatment_ontology: The treatment ontology to filter
            min_guidelines: Minimum number of different guidelines a treatment must appear in
            verbose: Whether to print progress information

        Returns:
            Filtered TreatmentOntology with only treatments meeting the threshold
        """
        if verbose:
            print(f"\n{'=' * 80}")
            print("Treatment filtering by guideline mentions")
            print(f"{'=' * 80}")
            print(f"Initial treatments: {treatment_ontology.total_treatments}")
            print(f"Minimum guidelines required: {min_guidelines}")

        filtered_treatments = []
        removed_count = 0

        # Filter treatments based on guideline mentions
        for treatment_ref in treatment_ontology.treatments:
            # Count unique guidelines this treatment is mentioned in
            unique_guidelines = set(
                ref.guideline_id for ref in treatment_ref.references
            )
            num_guidelines = len(unique_guidelines)

            # Sanity check: References of parent treatments should be a superset of child treatment references
            if treatment_ref.treatment.is_variant_of:
                parent_refs = [
                    ref
                    for ref in treatment_ontology.treatments
                    if ref.treatment.id == treatment_ref.treatment.is_variant_of
                ]
                for parent_ref in parent_refs:
                    parent_guidelines = set(
                        ref.guideline_id for ref in parent_ref.references
                    )
                    if not unique_guidelines.issubset(parent_guidelines):
                        raise RuntimeError(
                            f"Data integrity issue: Treatment '{treatment_ref.treatment.name}' (ID: {treatment_ref.treatment.id}) is a variant of '{parent_ref.treatment.name}' (ID: {parent_ref.treatment.id}), but is associated with references not present in the parent treatment."
                        )

            if num_guidelines >= min_guidelines:
                filtered_treatments.append(treatment_ref)
            else:
                if verbose:
                    print(
                        f"  - Removing '{treatment_ref.treatment.name}' (mentioned in {num_guidelines} guideline(s))"
                    )
                removed_count += 1

        if verbose:
            print(f"\nRemoved {removed_count} treatment(s) below threshold")

        result = TreatmentOntology(treatments=filtered_treatments)

        if verbose:
            print(f"\n{'=' * 80}")
            print("Filtering complete")
            print(f"{'=' * 80}")
            print(f"Final treatments: {result.total_treatments}")
            print(
                f"Total removed: {treatment_ontology.total_treatments - result.total_treatments}"
            )

        return result

    def filter_to_singular_leaves(
        self, treatment_ontology: TreatmentOntology, verbose: bool = False
    ) -> TreatmentOntology:
        """
        Remove combination treatments and non-leaf treatments.

        Rules:
        1. Remove combination treatments (treatments whose `is_variant_of` has
           more than one parent id).
        2. Remove non-leaf treatments (treatments that are referenced as a
           parent by any other treatment's `is_variant_of`).

        Args:
            treatment_ontology: TreatmentOntology to filter
            verbose: Whether to print progress information

        Returns:
            Filtered TreatmentOntology
        """
        if verbose:
            print(f"\n{'=' * 80}")
            print("Remove combinations and non-leaf treatments")
            print(f"{'=' * 80}")
            print(f"Initial treatments: {treatment_ontology.total_treatments}")

        singular_treatments = []
        removed_count = 0

        # Remove combination treatments (those with more than one parent)
        for treatment_ref in treatment_ontology.treatments:
            t = treatment_ref.treatment

            if len(t.is_variant_of) > 1:
                if verbose:
                    print(
                        f"  - Removing combination '{t.name}' (parents: {t.is_variant_of})"
                    )
                removed_count += 1
                continue

            singular_treatments.append(treatment_ref)

        # Build set of all parent ids referenced by any treatment
        parent_ids = set()
        for tr in singular_treatments:
            parent_ids.update(tr.treatment.is_variant_of)

        filtered_treatments = [
            deepcopy(tr)
            for tr in singular_treatments
            if tr.treatment.id not in parent_ids
        ]
        for treatment in singular_treatments:
            if treatment.treatment.id in parent_ids:
                if verbose:
                    print(
                        f"  - Removing non-leaf '{treatment.treatment.name}' (ID: {treatment.treatment.id})"
                    )
                removed_count += 1

        # Clear invalid parent references for the remaining leaf treatments
        for treatment in filtered_treatments:
            treatment.treatment.is_variant_of = []

        if verbose:
            print(f"\nRemoved {removed_count} treatment(s) meeting removal criteria")

        result = TreatmentOntology(treatments=filtered_treatments)

        if verbose:
            print(f"\n{'=' * 80}")
            print("Filtering complete")
            print(f"{'=' * 80}")
            print(f"Final treatments: {result.total_treatments}")
            print(
                f"Total removed: {treatment_ontology.total_treatments - result.total_treatments}"
            )

        return result
