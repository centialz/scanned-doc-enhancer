"""The function that starts the application.

Running ``python -m document_enhancer`` calls ``main()`` from ``__main__.py``.
With no arguments it only confirms that the program can start. With an input
and output PDF it renders, optionally saves page images, enhances the pages
with a selected preset, and exports the result as a new PDF.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Sequence

from .pdf import (
    PdfError,
    export_images_to_pdf,
    open_pdf,
    render_pdf,
    save_rendered_pages,
)
from .processing import (
    EnhancementError,
    clean_config,
    enhance_image,
    high_contrast_config,
    natural_config,
)

PRESET_CONFIGS = {
    "natural": natural_config,
    "clean": clean_config,
    "high_contrast": high_contrast_config,
}


def _positive_dpi(value: str) -> float:
    """Parse a positive finite DPI value for argparse."""
    try:
        dpi = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"DPI must be a number greater than zero. Received: {value!r}."
        ) from error
    if not math.isfinite(dpi) or dpi <= 0:
        raise argparse.ArgumentTypeError(
            f"DPI must be a number greater than zero. Received: {value!r}."
        )
    return dpi


def _build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for a full enhancement run."""
    parser = argparse.ArgumentParser(
        prog="python -m document_enhancer",
        description=(
            "Render a scanned PDF, enhance each page with a preset, and "
            "export the enhanced pages as a new PDF."
        ),
    )
    parser.add_argument("input_pdf", help="Path to the source PDF (never modified).")
    parser.add_argument("output_pdf", help="Path for the enhanced PDF to create.")
    parser.add_argument(
        "--dpi",
        type=_positive_dpi,
        default=300.0,
        help="Resolution for rendering and page sizing (default: 300.0).",
    )
    parser.add_argument(
        "--preset",
        choices=tuple(PRESET_CONFIGS),
        default="clean",
        help="Enhancement preset to apply (default: clean).",
    )
    parser.add_argument(
        "--temp-dir",
        default=None,
        help="Optional folder in which to save rendered page PNGs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line application and return an exit status.

    Calling with no arguments preserves the original ready message and does
    not open, change, or save any document.
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        print("Document enhancer is ready.")
        print("No document was changed. Enhancement features are not built yet.")
        return 0

    parser = _build_parser()
    try:
        args = parser.parse_args(arguments)
    except SystemExit as error:
        code = error.code
        return code if isinstance(code, int) else 1

    input_path = Path(args.input_pdf)
    output_path = Path(args.output_pdf)
    if not input_path.is_file():
        print(f"Error: Input PDF not found: {input_path}", file=sys.stderr)
        return 1
    try:
        if input_path.resolve() == output_path.resolve():
            print(
                "Error: Output PDF must be different from input PDF so the "
                "original is not changed.",
                file=sys.stderr,
            )
            return 1
    except OSError as error:
        print(f"Error: Could not check input and output paths: {error}", file=sys.stderr)
        return 1

    config_factory = PRESET_CONFIGS[args.preset]
    try:
        with open_pdf(input_path) as pdf:
            rendered = render_pdf(pdf, dpi=args.dpi)

        if args.temp_dir is not None:
            save_rendered_pages(rendered, Path(args.temp_dir))

        config = config_factory()
        enhanced_images = [
            enhance_image(page.image, config) for page in rendered.pages
        ]
        saved_path = export_images_to_pdf(
            enhanced_images,
            output_path,
            dpi=args.dpi,
        )
    except (PdfError, EnhancementError, OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Saved enhanced PDF: {saved_path}")
    return 0
