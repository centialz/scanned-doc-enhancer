"""Integration tests from a synthetic PDF through rendering and enhancement."""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pymupdf

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from document_enhancer.pdf import open_pdf, render_pdf  # noqa: E402
from document_enhancer.processing import (  # noqa: E402
    clean_config,
    enhance_image,
    high_contrast_config,
    natural_config,
)


def _write_two_page_pdf(path: Path) -> None:
    """Create a two-page PDF with shaded paper, dark text bars, and marks."""
    document = pymupdf.open()
    try:
        for page_number in (1, 2):
            page = document.new_page(width=240, height=320)
            paper = (0.86, 0.86, 0.86)
            page.draw_rect(page.rect, color=paper, fill=paper, width=0)

            # A shaded strip on the left simulates uneven lighting.
            for x in range(0, 48, 8):
                shade = 0.55 + (x / 48.0) * 0.25
                rect = pymupdf.Rect(x, 0, x + 8, 320)
                colour = (shade, shade, shade)
                page.draw_rect(rect, color=colour, fill=colour, width=0)

            # Dark text-like bars.
            ink = (0.1, 0.1, 0.1)
            for y in range(60, 190, 26):
                rect = pymupdf.Rect(65, y, 185, y + 10)
                page.draw_rect(rect, color=ink, fill=ink, width=0)

            # A faint thin line.
            faint = (0.55, 0.55, 0.55)
            page.draw_rect(
                pymupdf.Rect(40, 250, 200, 252),
                color=faint,
                fill=faint,
                width=0,
            )

            # Different coloured mark on each page.
            if page_number == 1:
                mark = (0.75, 0.15, 0.15)
            else:
                mark = (0.15, 0.15, 0.75)
            page.draw_rect(
                pymupdf.Rect(170, 275, 215, 305),
                color=mark,
                fill=mark,
                width=0,
            )
        document.save(path)
    finally:
        document.close()


class TestPdfEnhancementIntegration(unittest.TestCase):
    def test_two_page_pdf_open_render_enhance_preserves_pdf_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            folder_path = Path(folder)
            pdf_path = folder_path / "two_page_scan.pdf"
            _write_two_page_pdf(pdf_path)
            original_bytes = pdf_path.read_bytes()

            with open_pdf(pdf_path) as pdf:
                self.assertEqual(pdf.page_count, 2)
                rendered = render_pdf(pdf, dpi=72)
            self.assertTrue(pdf.closed)

            self.assertEqual(len(rendered.pages), 2)
            self.assertEqual([page.page_number for page in rendered.pages], [1, 2])

            for page in rendered.pages:
                source = page.image
                source_before = source.copy()
                enhanced = enhance_image(source, clean_config())

                self.assertIsInstance(enhanced, np.ndarray)
                self.assertEqual(enhanced.shape, source.shape)
                self.assertEqual(enhanced.dtype, np.uint8)
                self.assertEqual(enhanced.ndim, 3)
                self.assertEqual(enhanced.shape[2], 3)
                self.assertGreaterEqual(int(enhanced.min()), 0)
                self.assertLessEqual(int(enhanced.max()), 255)
                self.assertIsNot(enhanced, source)
                self.assertFalse(np.shares_memory(enhanced, source))
                np.testing.assert_array_equal(source, source_before)
                self.assertFalse(np.array_equal(enhanced, source))
                self.assertEqual(pdf_path.read_bytes(), original_bytes)

            # Default and other preset configurations also work on rendered pages.
            for page in rendered.pages:
                default_output = enhance_image(page.image)
                natural_output = enhance_image(page.image, natural_config())
                high_output = enhance_image(page.image, high_contrast_config())
                for output in (default_output, natural_output, high_output):
                    self.assertEqual(output.shape, page.image.shape)
                    self.assertEqual(output.dtype, np.uint8)

            self.assertEqual(pdf_path.read_bytes(), original_bytes)
            self.assertTrue(pdf_path.is_file())
            self.assertTrue(folder_path.is_dir())

        self.assertFalse(folder_path.exists())

    def test_rendered_images_remain_usable_after_temp_files_are_removed(self) -> None:
        folder_path = Path(tempfile.mkdtemp(prefix="document_enhancer_processing_test_"))
        try:
            pdf_path = folder_path / "scan.pdf"
            _write_two_page_pdf(pdf_path)
            original_bytes = pdf_path.read_bytes()
            with open_pdf(pdf_path) as pdf:
                rendered = render_pdf(pdf, dpi=72)
            self.assertEqual(pdf_path.read_bytes(), original_bytes)
        finally:
            shutil.rmtree(folder_path)

        self.assertFalse(folder_path.exists())
        self.assertEqual(len(rendered.pages), 2)
        for page in rendered.pages:
            enhanced = enhance_image(page.image, clean_config())
            self.assertEqual(enhanced.shape, page.image.shape)
            self.assertEqual(enhanced.dtype, np.uint8)
            self.assertGreaterEqual(int(enhanced.min()), 0)
            self.assertLessEqual(int(enhanced.max()), 255)


if __name__ == "__main__":
    unittest.main()
