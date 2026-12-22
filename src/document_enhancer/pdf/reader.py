"""Open an existing PDF for reading.

The original file is never written to. Use ``open_pdf`` as a context
manager (a ``with`` statement) so the file is closed even when an error
happens:

    with open_pdf("scan.pdf") as pdf:
        print(pdf.page_count)
"""

from pathlib import Path

import pymupdf

from .errors import InvalidPdfError, PdfError, PdfNotFoundError


class OpenedPdf:
    """A PDF that has been opened for reading and must be closed afterward.

    You normally create one with ``open_pdf``, not by calling this class
    directly.
    """

    def __init__(self, path: Path, document: pymupdf.Document) -> None:
        self.path = path
        self._document = document
        self._closed = False

    @property
    def page_count(self) -> int:
        """How many pages the PDF contains."""
        return self._require_open().page_count

    @property
    def closed(self) -> bool:
        """True after ``close()`` has released the file."""
        return self._closed

    def close(self) -> None:
        """Release the PDF file. Safe to call more than once."""
        if self._closed:
            return
        self._document.close()
        self._closed = True

    def _require_open(self) -> pymupdf.Document:
        """Return the underlying document, or explain that it was closed.

        Other modules in this package use this. Application code should
        use ``page_count`` and ``render_pdf`` instead.
        """
        if self._closed:
            raise PdfError(f"This PDF has already been closed: {self.path}")
        return self._document

    def __enter__(self) -> "OpenedPdf":
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.close()
        # False means: if something failed inside the ``with`` block,
        # do not hide that failure.
        return False


def open_pdf(path: str | Path) -> OpenedPdf:
    """Open a PDF for reading.

    Raises a ``PdfError`` with a clear message when the path is missing,
    the file is empty, the file is damaged, or it is not a PDF. Password-
    protected PDFs are rejected because their pages cannot be read.
    """
    pdf_path = Path(path)
    if not pdf_path.exists():
        raise PdfNotFoundError(f"No file was found at this path: {pdf_path}")
    if not pdf_path.is_file():
        raise InvalidPdfError(f"This path is a folder, so it cannot be opened as a PDF: {pdf_path}")

    pdf_path = pdf_path.resolve()
    document = _open_document(pdf_path)
    try:
        _validate_document(pdf_path, document)
    except Exception:
        document.close()
        raise
    return OpenedPdf(pdf_path, document)


def _open_document(path: Path) -> pymupdf.Document:
    """Ask PyMuPDF to open the file, and translate its errors."""
    try:
        # PyMuPDF opens the file for reading. This function never saves it.
        return pymupdf.open(path)
    except pymupdf.FileNotFoundError as error:
        raise PdfNotFoundError(f"No file was found at this path: {path}") from error
    except pymupdf.EmptyFileError as error:
        raise InvalidPdfError(f"This file is empty, so it is not a readable PDF: {path}") from error
    except pymupdf.FileDataError as error:
        raise InvalidPdfError(
            f"This file could not be read as a PDF. It may be damaged, or it may not be a PDF: {path}"
        ) from error


def _validate_document(path: Path, document: pymupdf.Document) -> None:
    """Reject files PyMuPDF opened that are still not readable PDFs."""
    if document.needs_pass:
        raise InvalidPdfError(f"This PDF is password-protected, so its pages cannot be read: {path}")
    if not document.is_pdf:
        raise InvalidPdfError(f"This file is not a PDF: {path}")
