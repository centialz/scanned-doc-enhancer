"""Create a multi-page PDF from ordered RGB page images.

Each image becomes one PDF page. Page dimensions are derived from the image
pixel size and the chosen DPI using PDF points (72 points per inch), so the
pixels are not stretched. Input arrays are only read, never modified.
"""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pymupdf
from PIL import Image

from ..processing.validation import validate_rgb_image
from .errors import PdfError
from .render import validate_dpi

DEFAULT_EXPORT_DPI = 300.0


class PdfExportError(PdfError):
    """The page images could not be exported as a PDF."""


def export_images_to_pdf(
    images: Iterable[np.ndarray],
    output_path: str | Path,
    dpi: float = DEFAULT_EXPORT_DPI,
) -> Path:
    """Write an ordered sequence of RGB images to a multi-page PDF.

    Parameters
    ----------
    images:
        An ordered sequence of ``uint8`` RGB NumPy arrays shaped
        ``(height, width, 3)``. One PDF page is created per image, in the
        same order. The arrays are never modified.
    output_path:
        Destination PDF path. Missing parent folders are created. Existing
        directories and non-path values are rejected; unrelated files are
        never touched.
    dpi:
        Resolution used to convert pixel dimensions to PDF page size in
        points: ``points = pixels * 72.0 / dpi``. Must be a positive finite
        number.

    Returns
    -------
    pathlib.Path
        The path of the written PDF.

    Raises
    ------
    PdfExportError
        If the image sequence is empty or not iterable, the destination is
        a directory, or the PDF cannot be written.
    InvalidImageError
        If any item is not a non-empty ``uint8`` RGB NumPy image.
    InvalidDpiError
        If ``dpi`` is not a positive finite number.
    """
    image_list = _validate_image_sequence(images)
    checked_dpi = validate_dpi(dpi)
    destination = _validate_output_path(output_path)

    pdf_bytes = _build_pdf_bytes(image_list, checked_dpi)
    _write_pdf_atomically(destination, pdf_bytes)
    return destination.resolve()


def _validate_image_sequence(images: Iterable[np.ndarray]) -> list[np.ndarray]:
    """Return images as a list after checking it is non-empty and valid."""
    if images is None or isinstance(images, (str, bytes, bytearray)):
        raise PdfExportError(
            "Images must be an ordered sequence of RGB NumPy arrays."
        )
    try:
        image_list = list(images)
    except TypeError as error:
        raise PdfExportError(
            "Images must be an ordered sequence of RGB NumPy arrays."
        ) from error

    if not image_list:
        raise PdfExportError("At least one RGB image is required to create a PDF.")

    for image in image_list:
        validate_rgb_image(image)
    return image_list


def _validate_output_path(output_path: str | Path) -> Path:
    """Return a usable output path, rejecting directories and bad types."""
    if not isinstance(output_path, (str, os.PathLike)):
        raise PdfExportError(
            f"Output path must be a file path. Received: {type(output_path).__name__}."
        )
    path = Path(output_path)
    try:
        if path.exists() and path.is_dir():
            raise PdfExportError(
                f"Output path is a directory, not a PDF file: {path}"
            )
    except OSError as error:
        raise PdfExportError(f"Output path could not be checked: {path}") from error
    return path


def _image_to_png(image: np.ndarray) -> bytes:
    """Encode one validated RGB image as lossless PNG bytes for embedding."""
    buffer = io.BytesIO()
    try:
        Image.fromarray(np.ascontiguousarray(image)).save(buffer, format="PNG")
    except OSError as error:
        raise PdfExportError("A page image could not be encoded for the PDF.") from error
    return buffer.getvalue()


def _build_pdf_bytes(image_list: list[np.ndarray], dpi: float) -> bytes:
    """Build the PDF in memory and always close the PyMuPDF document."""
    try:
        document = pymupdf.open()
    except Exception as error:
        raise PdfExportError(f"The PDF could not be created: {error}") from error
    try:
        for page_number, image in enumerate(image_list, start=1):
            height, width = image.shape[:2]
            page_width = width * 72.0 / dpi
            page_height = height * 72.0 / dpi
            try:
                page = document.new_page(width=page_width, height=page_height)
                page.insert_image(
                    page.rect,
                    stream=_image_to_png(image),
                    keep_proportion=True,
                )
            except Exception as error:
                raise PdfExportError(
                    f"Could not add page {page_number} to the PDF: {error}"
                ) from error

        try:
            return document.tobytes(garbage=3, deflate=True)
        except Exception as error:
            raise PdfExportError(f"The PDF could not be written: {error}") from error
    finally:
        document.close()


def _write_pdf_atomically(destination: Path, pdf_bytes: bytes) -> None:
    """Create parent folders and replace only the destination file safely."""
    parent = destination.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise PdfExportError(
            f"The output folder could not be created: {parent}"
        ) from error
    if not parent.is_dir():
        raise PdfExportError(f"Output folder is not a directory: {parent}")

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(pdf_bytes)
        os.replace(temporary_path, destination)
        temporary_path = None
    except OSError as error:
        raise PdfExportError(f"The PDF could not be saved: {destination}") from error
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
