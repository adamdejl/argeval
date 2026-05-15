"""PDF to structured document conversion using Docling."""

from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.document import ConversionResult
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
)


class PdfConverter:
    """Converts PDF documents to structured format using Docling."""

    def __init__(
        self,
        models_path: str | None = None,
        generate_pictures: bool = False,
        images_scale: int = 4,
    ):
        """
        Initialize PDF converter.

        Args:
            models_path: Path to cached models (optional)
            generate_pictures: Whether to extract images from PDF
            images_scale: Scale factor for extracted images
        """
        pipeline_options = PdfPipelineOptions()
        if models_path:
            pipeline_options.artifacts_path = models_path
        pipeline_options.generate_picture_images = generate_pictures
        pipeline_options.images_scale = images_scale

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )

    def convert(self, pdf_path: str | Path) -> ConversionResult:
        """
        Convert a PDF document to structured format.

        Args:
            pdf_path: Path to PDF file

        Returns:
            ConversionResult containing the structured document

        Raises:
            FileNotFoundError: If PDF file doesn't exist
            ValueError: If conversion fails
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        result = self.converter.convert(pdf_path)
        return result
