from .types import ParameterSpec

GBM_CONDITION = "The patient has been newly diagnosed with glioblastoma (GBM)."

GBM_PARAMETERS: dict[str, ParameterSpec] = {
    "age": {
        "name": "Age",
        "description": "Age of the patient in years",
        "possible_values": [50, 65, 75, 85],
    },
    "sex": {
        "name": "Sex",
        "description": "Biological sex of the patient",
        "possible_values": ["male", "female"],
    },
    "mgmt": {
        "name": "MGMT methylation status",
        "description": "The MGMT promoter methylation status of the tumour",
        "possible_values": ["methylated", "unknown", "unmethylated"],
    },
    "kps": {
        "name": "Karnofsky Performance Status (KPS)",
        "description": "A numerical score indicating the performance status of the patient",
        "possible_values": [10, 30, 50, 70, 90],
    },
    "location": {
        "name": "Tumour location",
        "description": "The location of the tumour in the brain",
        "possible_values": ["non-dominant frontal lobe", "thalamus", "brainstem"],
    },
}
