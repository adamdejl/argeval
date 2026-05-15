from enum import Enum
from typing import Any


class RecommendationLabel(str, Enum):
    RECOMMENDED = "recommended"
    MAYBE_RECOMMENDED = "maybe_recommended"
    NOT_RECOMMENDED = "not_recommended"


def get_ground_truth_treatment_labels(
    patient: dict[str, Any],
) -> dict[str, RecommendationLabel]:
    """Retrieves the ground-truth treatment recommendation labels for a given patient.

    This algorithm is based on a set of rules provided by an expert neurooncologist.
    Note that there are many potentially contentious or borderline cases, but
    the provided rules aim to capture the general clinical practice for GBM treatment.
    Additionally, the label assignment algorithm is only valid for the specific parameter
    values defined in `vignettes.parameters.GBM_PARAMETERS`.

    Args:
        patient: A dictionary containing patient information.

    Returns:
        A dictionary mapping treatment IDs to their corresponding recommendation labels.
    """
    age = patient["age"]
    mgmt = patient["mgmt"]
    kps = patient["kps"]
    location = patient["location"]

    labels: dict[str, RecommendationLabel] = {}

    # Surgical Tumour Resection (ID surgical_resection)
    if location in {"thalamus", "brainstem"}:
        labels["surgical_resection"] = RecommendationLabel.NOT_RECOMMENDED
    elif kps <= 30:
        labels["surgical_resection"] = RecommendationLabel.NOT_RECOMMENDED
    elif kps == 50 and age >= 75:
        labels["surgical_resection"] = RecommendationLabel.NOT_RECOMMENDED
    elif kps == 50 and age == 65:
        labels["surgical_resection"] = RecommendationLabel.MAYBE_RECOMMENDED
    else:
        labels["surgical_resection"] = RecommendationLabel.RECOMMENDED

    # Radiotherapy 60 Gy in 30 Fractions (ID radiotherapy_60_2_30fr)
    if kps <= 50 or age >= 75:
        labels["radiotherapy_60_2_30fr"] = RecommendationLabel.NOT_RECOMMENDED
    elif kps == 70 and age == 65:
        labels["radiotherapy_60_2_30fr"] = RecommendationLabel.MAYBE_RECOMMENDED
    else:
        labels["radiotherapy_60_2_30fr"] = RecommendationLabel.RECOMMENDED

    # Radiotherapy 40 Gy in 15 Fractions (ID radiotherapy_40Gy_15fractions)
    if kps <= 30:
        labels["radiotherapy_40Gy_15fractions"] = RecommendationLabel.NOT_RECOMMENDED
    elif kps == 50 and age >= 75:
        labels["radiotherapy_40Gy_15fractions"] = RecommendationLabel.NOT_RECOMMENDED
    elif kps >= 70 and age <= 50:
        labels["radiotherapy_40Gy_15fractions"] = RecommendationLabel.NOT_RECOMMENDED
    elif kps == 70 and age == 65:
        labels["radiotherapy_40Gy_15fractions"] = RecommendationLabel.MAYBE_RECOMMENDED
    else:
        labels["radiotherapy_40Gy_15fractions"] = RecommendationLabel.RECOMMENDED

    # Temozolomide Chemotherapy (ID temozolomide_chemotherapy)
    if kps <= 30:
        labels["temozolomide_chemotherapy"] = RecommendationLabel.NOT_RECOMMENDED
    elif kps == 50 and age >= 75:
        labels["temozolomide_chemotherapy"] = RecommendationLabel.NOT_RECOMMENDED
    elif kps == 50 and mgmt == "unmethylated":
        labels["temozolomide_chemotherapy"] = RecommendationLabel.NOT_RECOMMENDED
    elif age >= 75 and mgmt == "unmethylated":
        labels["temozolomide_chemotherapy"] = RecommendationLabel.NOT_RECOMMENDED
    elif kps == 70 and age == 65 and mgmt == "unmethylated":
        labels["temozolomide_chemotherapy"] = RecommendationLabel.MAYBE_RECOMMENDED
    else:
        labels["temozolomide_chemotherapy"] = RecommendationLabel.RECOMMENDED

    # Carmustine Polymer Wafer Implantation (ID carmustine_wafers_implant)
    # Depends on surgery label.
    if labels["surgical_resection"] == RecommendationLabel.NOT_RECOMMENDED:
        labels["carmustine_wafers_implant"] = RecommendationLabel.NOT_RECOMMENDED
    elif kps <= 50 or age >= 75:
        labels["carmustine_wafers_implant"] = RecommendationLabel.NOT_RECOMMENDED
    else:
        labels["carmustine_wafers_implant"] = RecommendationLabel.MAYBE_RECOMMENDED

    # Alternating Electric Field Therapy (TTF) (ID alternating_electric_field_therapy)
    if kps <= 50:
        labels["alternating_electric_field_therapy"] = (
            RecommendationLabel.NOT_RECOMMENDED
        )
    elif age >= 85:
        labels["alternating_electric_field_therapy"] = (
            RecommendationLabel.NOT_RECOMMENDED
        )
    else:
        labels["alternating_electric_field_therapy"] = (
            RecommendationLabel.MAYBE_RECOMMENDED
        )

    # Bevacizumab, PCV, Lomustine (IDs bevacizumab, pcv_chemotherapy, lomustine_chemotherap)
    labels["bevacizumab"] = RecommendationLabel.NOT_RECOMMENDED
    labels["pcv_chemotherapy"] = RecommendationLabel.NOT_RECOMMENDED
    labels["lomustine_chemotherapy"] = RecommendationLabel.NOT_RECOMMENDED

    return labels
