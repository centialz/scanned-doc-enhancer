"""Errors raised while opening, rendering, or saving a PDF.

Callers can catch ``PdfError`` to handle any of these problems, or catch
one of the more specific errors below when the difference matters.
"""


class PdfError(Exception):
    """A problem while opening, rendering, or saving a PDF."""


class PdfNotFoundError(PdfError):
    """The given path does not point to a file."""


class InvalidPdfError(PdfError):
    """The file exists, but it is not a readable PDF."""


class EmptyPdfError(PdfError):
    """The PDF opened, but it has no pages."""


class InvalidDpiError(PdfError):
    """The requested rendering resolution cannot be used."""


class PdfStorageError(PdfError):
    """Rendered page images could not be saved."""
