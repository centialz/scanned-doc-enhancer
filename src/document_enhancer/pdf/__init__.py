"""Open scanned PDFs and render their pages to images.

PyMuPDF is imported as ``pymupdf``. The older ``fitz`` name is not used.

Typical use::

    from document_enhancer.pdf import open_pdf, render_pdf, save_rendered_pages

    with open_pdf("scan.pdf") as pdf:
        rendered = render_pdf(pdf)  # 300 DPI RGB images, in page order
        paths = save_rendered_pages(rendered)

The original PDF is not modified. The ``with`` statement closes it.
"""

from .errors import (
    EmptyPdfError,
    InvalidDpiError,
    InvalidPdfError,
    PdfError,
    PdfNotFoundError,
    PdfStorageError,
)
from .export import PdfExportError, export_images_to_pdf
from .reader import OpenedPdf, open_pdf
from .render import (
    DEFAULT_DPI,
    RenderedDocument,
    RenderedPage,
    render_pdf,
    render_pdf_file,
)
from .storage import default_output_directory, save_rendered_pages

__all__ = [
    "DEFAULT_DPI",
    "EmptyPdfError",
    "InvalidDpiError",
    "InvalidPdfError",
    "OpenedPdf",
    "PdfError",
    "PdfExportError",
    "PdfNotFoundError",
    "PdfStorageError",
    "RenderedDocument",
    "RenderedPage",
    "default_output_directory",
    "export_images_to_pdf",
    "open_pdf",
    "render_pdf",
    "render_pdf_file",
    "save_rendered_pages",
]
