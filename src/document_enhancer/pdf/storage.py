"""Save rendered PDF pages as temporary PNG files.

Files are named ``page_001.png``, ``page_002.png``, and so on, in page
order. The output folder is created when it does not already exist.

Only those page image names are written. Other files in the folder are
left in place and are never deleted. A second save into the same folder
replaces ``page_001.png`` and the other page images from this function.
"""

import tempfile
from pathlib import Path

from PIL import Image

from .errors import EmptyPdfError, PdfStorageError
from .render import RenderedDocument


def default_output_directory() -> Path:
    """A temporary folder used when the caller does not choose one.

    It lives in the operating system's temporary area, in a
    ``document_enhancer`` folder, away from the original PDFs.
    """
    return Path(tempfile.gettempdir()) / "document_enhancer" / "rendered_pages"


def save_rendered_pages(rendered: RenderedDocument, output_dir: str | Path | None = None) -> list[Path]:
    """Write each rendered page to a PNG file and return the paths, in order."""
    if not isinstance(rendered, RenderedDocument):
        raise TypeError("save_rendered_pages expects the result of render_pdf().")
    if not rendered.pages:
        raise EmptyPdfError("There are no rendered pages to save.")

    destination_dir = _prepare_output_directory(
        default_output_directory() if output_dir is None else Path(output_dir)
    )
    saved_paths: list[Path] = []
    for index, page in enumerate(rendered.pages, start=1):
        filename = f"page_{index:03d}.png"
        destination = destination_dir / filename
        # The name is built here, so it cannot point outside the output folder.
        if destination.parent != destination_dir:
            raise PdfStorageError(f"Refusing to write outside the output folder: {destination}")
        _write_png(page.image, destination)
        saved_paths.append(destination)
    return saved_paths


def _prepare_output_directory(output_dir: Path) -> Path:
    """Create the output folder, without changing unrelated paths."""
    if output_dir.exists() and not output_dir.is_dir():
        raise PdfStorageError(
            f"Cannot use this output folder because a file with that name already exists: {output_dir}"
        )
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise PdfStorageError(f"The output folder could not be created: {output_dir}") from error
    return output_dir.resolve()


def _write_png(image, destination: Path) -> None:
    """Save one RGB image. Pillow is used so the red, green, and blue order stays as-is."""
    if getattr(image, "ndim", None) != 3 or image.shape[2] != 3:
        raise PdfStorageError(f"Cannot save this page because it is not an RGB image: {destination.name}")
    try:
        Image.fromarray(image, mode="RGB").save(destination, format="PNG")
    except OSError as error:
        raise PdfStorageError(f"The page image could not be saved: {destination}") from error
