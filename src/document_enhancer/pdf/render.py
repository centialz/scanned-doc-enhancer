"""Turn each page of an opened PDF into an RGB image.

PDF pages are measured in points. There are 72 points in an inch.
Rendering at 300 DPI means 300 pixels per inch, so each point becomes
300 / 72 pixels. The same scale is used for width and height, which
keeps the page's original proportions.
"""

import math
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import numpy as np
import pymupdf

from .errors import EmptyPdfError, InvalidDpiError, PdfError
from .reader import OpenedPdf, open_pdf

# Dots per inch. 300 is a common choice for a clear scan of a paper page.
DEFAULT_DPI = 300


@dataclass(frozen=True)
class RenderedPage:
    """One PDF page converted to an image.

    ``page_number`` starts at 1, in the same order as the PDF.
    ``image`` is a NumPy array of shape (height, width, 3). Each pixel
    has red, green, and blue values from 0 to 255.
    ``width_points`` and ``height_points`` are the page size in the PDF,
    before it was turned into pixels.
    """

    page_number: int
    image: np.ndarray
    dpi: float
    width_points: float
    height_points: float

    @property
    def width(self) -> int:
        """Image width in pixels."""
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        """Image height in pixels."""
        return int(self.image.shape[0])


@dataclass(frozen=True)
class RenderedDocument:
    """Every rendered page from one PDF, in page order."""

    source_path: Path
    dpi: float
    pages: tuple[RenderedPage, ...]


def render_pdf(pdf: OpenedPdf, dpi: float = DEFAULT_DPI) -> RenderedDocument:
    """Render every page of an opened PDF.

    The PDF stays open. Close it with the ``with`` statement around
    ``open_pdf``. The returned images are copies, so they remain usable
    after the PDF is closed.
    """
    if not isinstance(pdf, OpenedPdf):
        raise TypeError("render_pdf expects a PDF opened with open_pdf().")

    checked_dpi = validate_dpi(dpi)
    document = pdf._require_open()
    if document.page_count == 0:
        raise EmptyPdfError(f"This PDF has no pages to render: {pdf.path}")

    pages = tuple(
        _render_page(document[index], page_number=index + 1, dpi=checked_dpi)
        for index in range(document.page_count)
    )
    return RenderedDocument(source_path=pdf.path, dpi=checked_dpi, pages=pages)


def render_pdf_file(path, dpi: float = DEFAULT_DPI) -> RenderedDocument:
    """Open a PDF, render every page, and close the file."""
    with open_pdf(path) as pdf:
        return render_pdf(pdf, dpi=dpi)


def validate_dpi(dpi: object) -> float:
    """Return dpi as a float, or raise ``InvalidDpiError``."""
    if isinstance(dpi, bool) or not isinstance(dpi, Real):
        raise InvalidDpiError(f"DPI must be a number greater than zero. Received: {dpi!r}.")
    value = float(dpi)
    if not math.isfinite(value) or value <= 0:
        raise InvalidDpiError(f"DPI must be a number greater than zero. Received: {dpi!r}.")
    return value


def _render_page(page: pymupdf.Page, page_number: int, dpi: float) -> RenderedPage:
    """Render one page to an RGB image without stretching it."""
    bounds = page.rect
    # PDF points are 1/72 inch. The same zoom on both axes keeps the page shape.
    # A matrix is used instead of the dpi argument because that argument only
    # accepts a whole number, and the scale itself is what controls the pixels.
    zoom = dpi / 72
    pixmap = page.get_pixmap(
        matrix=pymupdf.Matrix(zoom, zoom),
        colorspace=pymupdf.csRGB,
        alpha=False,
    )
    image = _pixmap_to_rgb(pixmap)
    if image.size == 0 or image.shape[0] < 1 or image.shape[1] < 1:
        raise InvalidDpiError(
            f"DPI of {dpi} is too low to produce a visible image of page {page_number}."
        )
    return RenderedPage(
        page_number=page_number,
        image=image,
        dpi=dpi,
        width_points=float(bounds.width),
        height_points=float(bounds.height),
    )


def _pixmap_to_rgb(pixmap: pymupdf.Pixmap) -> np.ndarray:
    """Copy a PyMuPDF pixmap into an array this project owns.

    The copy matters: after the PDF is closed, the pixmap memory must
    not be the only place the pixels live.
    """
    if pixmap.n != 3:
        raise PdfError("A page was rendered in a format other than RGB, so it was not used.")

    width = pixmap.width
    height = pixmap.height
    channels = 3
    raw = np.frombuffer(pixmap.samples, dtype=np.uint8)
    row_stride = pixmap.stride
    if row_stride == width * channels:
        image = raw.reshape(height, width, channels)
    else:
        # Some images pad the end of each row. Keep only the real pixels.
        rows = raw.reshape(height, row_stride)
        image = rows[:, : width * channels].reshape(height, width, channels)
    return np.ascontiguousarray(image).copy()
