from argeval.models.types import BackgroundKnowledge, RecommendationResult
from argeval.ontology import TreatmentOntology
from argeval.vignettes import Vignette, VignetteGenerations

from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm.auto import tqdm

from typing import Protocol


class RecommenderModel[T: RecommendationResult](Protocol):
    """Protocol for treatment recommendation models."""

    def recommend_treatments(
        self,
        patient_information: str,
        treatment_ontology: TreatmentOntology,
        background_knowledge: BackgroundKnowledge,
        verbose: bool = False,
    ) -> T:
        """Generate treatment recommendations based on patient data.

        Args:
            patient_information: A string containing relevant patient information
                (e.g., symptoms, diagnosis, medical history).
            treatment_ontology: An ontology containing available treatments and
                their relationships.
            background_knowledge: A background knowledge object containing
                extracted information from the relevant sources.
            verbose: Whether to print progress information.

        Returns:
            A recommendation result containing treatment recommendations and
            (optionally) explanations.
        """
        ...

    def recommend_treatments_for_generations(
        self,
        vignette_generations: VignetteGenerations,
        treatment_ontology: TreatmentOntology,
        background_knowledge: BackgroundKnowledge,
        verbose: bool = False,
        max_workers: int = 4,
    ) -> list[tuple[Vignette, T]]:
        """Generate treatment recommendations for a dataset of vignette generations.

        Args:
            vignette_generations: A dataset containing multiple patient vignettes.
            treatment_ontology: An ontology containing available treatments and
                their relationships.
            background_knowledge: A background knowledge object containing
                extracted information from the relevant sources.
            verbose: Whether to print progress information.
            max_workers: Maximum number of parallel workers. If 1, runs sequentially.
                Defaults to 4 for parallel execution.
        """
        if verbose:
            print(f"\n{'=' * 80}")
            print("Treatment recommendation")
            print(f"{'=' * 80}")
            print(f"Processing {len(vignette_generations.vignettes)} vignette(s)")
            if max_workers > 1:
                print(f"Using {max_workers} parallel workers")
                print(
                    "Note: Verbose output from individual calls is disabled for readability"
                )

        # Disable verbose for individual calls if running in parallel
        individual_verbose = verbose and max_workers == 1

        def process_vignette(index: int, vignette: Vignette) -> tuple[int, Vignette, T]:
            """Process a single vignette and return with its original index."""
            result = self.recommend_treatments(
                patient_information=vignette.vignette,
                treatment_ontology=treatment_ontology,
                background_knowledge=background_knowledge,
                verbose=individual_verbose,
            )
            return (index, vignette, result)

        results_dict: dict[int, tuple[Vignette, T]] = {}

        executor = ThreadPoolExecutor(max_workers=max_workers)
        try:
            # Submit all tasks with indices to preserve order
            futures = [
                executor.submit(process_vignette, i, vignette)
                for i, vignette in enumerate(vignette_generations.vignettes)
            ]

            # Process completed tasks with progress bar
            with tqdm(
                total=len(vignette_generations.vignettes),
                disable=not verbose,
            ) as pbar:
                for future in as_completed(futures):
                    index, vignette, result = future.result()
                    results_dict[index] = (vignette, result)
                    pbar.update(1)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

        # Sort by index to maintain original order
        results = [results_dict[i] for i in range(len(vignette_generations.vignettes))]

        return results
