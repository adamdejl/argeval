import json

from argeval.ontology import (
    TreatmentFilter,
    TreatmentMiner,
    TreatmentOntology,
    TreatmentRefiner,
)


def main():
    #####################################################
    # 1. Mine and cache the initial treatment ontology. #
    #####################################################

    miner = TreatmentMiner(
        model_id="openai/gpt-oss-20b",
        max_tokens=16384,
        temperature=1.0,
        reasoning_effort="medium",
    )

    # Note: This script requires the medical guideline chunk data to be extracted first
    # using the `extract_chunks.py` script.
    treatment_ontology = miner.mine_treatments(
        extraction_result_paths=[
            "../outputs/guidelines/ESMO.json",
            "../outputs/guidelines/NCCN-GBM.json",
            "../outputs/guidelines/NICE-GBM.json",
            "../outputs/guidelines/SNO-EANO-GBM.json",
        ],
        medicine_field="oncology",
        condition_name_full="glioblastoma (GBM)",
        condition_name_short="GBM",
        verbose=True,
    )

    treatment_ontology.save_to_json("../outputs/treatments/gbm_raw.json")
    print()
    treatment_ontology.print()

    #####################################################################
    # 2. Refine the ontology to improve structure and remove artifacts. #
    #####################################################################

    with open("../outputs/treatments/gbm_raw.json", "r", encoding="utf-8") as f:
        data = json.load(f)
        treatment_ontology = TreatmentOntology(**data)

    refiner = TreatmentRefiner(
        model_id="openai/gpt-oss-20b",
        max_tokens=16384,
        temperature=1.0,
        reasoning_effort="medium",
    )

    refined_treatments = refiner.refine(
        treatment_ontology=treatment_ontology,
        medicine_field="oncology",
        condition_name_full="glioblastoma (GBM)",
        verbose=True,
    )

    refined_treatments.save_to_json("../outputs/treatments/gbm_refined.json")
    print()
    refined_treatments.print()

    ######################################################################
    # 3. Filter the ontology to a subset of most common leaf treatments. #
    ######################################################################

    with open("../outputs/treatments/gbm_refined.json", "r", encoding="utf-8") as f:
        data = json.load(f)
        refined_treatments = TreatmentOntology(**data)

    treatment_filter = TreatmentFilter()
    filtered_result = treatment_filter.filter_by_guideline_mentions(
        treatment_ontology=refined_treatments, min_guidelines=3, verbose=True
    )

    filtered_result.save_to_json("../outputs/treatments/gbm_filtered.json")
    print()
    filtered_result.print(include_mentions=False)

    print()
    print(80 * "—")
    print()

    filtered_leaves_result = treatment_filter.filter_to_singular_leaves(
        treatment_ontology=filtered_result, verbose=True
    )
    filtered_leaves_result.save_to_json(
        "../outputs/treatments/gbm_filtered_leaves.json"
    )
    print()
    filtered_leaves_result.print(include_mentions=False)


if __name__ == "__main__":
    main()
