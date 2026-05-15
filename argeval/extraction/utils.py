"""Utility functions for text processing."""

# Common ligatures that may appear in OCR output
LIGATURES = {
    "/uni0132": "IJ",
    "/uni0133": "ij",
    "/uni0152": "OE",
    "/uni0153": "oe",
    "/uniFB00": "ff",
    "/uniFB01": "fi",
    "/uniFB02": "fl",
    "/uniFB03": "ffi",
    "/uniFB04": "ffl",
    "/uniFB05": "ft",
    "/uniFB06": "st",
}


def normalize_text(text: str, ligatures: dict[str, str] | None = None) -> str:
    """
    Normalize text by fixing ligatures and removing spurious headers.

    Args:
        text: Input text to normalize
        ligatures: Custom ligature mapping (uses default if None)

    Returns:
        Normalized text
    """
    # Use default ligatures if none provided
    ligature_map = ligatures or LIGATURES

    # Replace ligatures
    for ligature, replacement in ligature_map.items():
        text = text.replace(" " + ligature + " ", replacement)

    # Remove spurious headers followed by lowercase text
    lines = text.split("\n")
    if len(lines) >= 2 and len(lines[0]) <= 50 and lines[1] and lines[1][0].islower():
        text = "\n".join(lines[1:])

    return text
