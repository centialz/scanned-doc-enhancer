"""Tests for opening a PDF, rendering its pages, and saving temporary images."""

import sys
import tempfile
import unittest
from pathlib import Path

import pymupdf
from PIL import Image

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from document_enhancer.pdf import (  # noqa: E402
    DEFAULT_DPI,
    EmptyPdfError,
    InvalidDpiError,
    InvalidPdfError,
    PdfNotFoundError,
    PdfStorageError,
    open_pdf,
    render_pdf,
    render_pdf_file,
    save_rendered_pages,
)

# A valid PDF whose page tree contains no pages. PyMuPDF cannot save a
# document until it has at least one page, so the test builds this file directly.
EMPTY_PDF = b"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Count 0 /Kids [] >>
endobj
xref
0 3
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
trailer
<< /Size 3 /Root 1 0 R >>
startxref
110
%%EOF
"""


def _write_colored_pdf(path: Path) -> None:
    """Create a 3-page PDF. Each page has a different size and a solid color."""
    colors = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    sizes = ((200, 400), (300, 300), (400, 200))
    document = pymupdf.open()
    try:
        for (width, height), color in zip(sizes, colors):
            page = document.new_page(width=width, height=height)
            page.draw_rect(page.rect, color=color, fill=color, width=0)
        document.save(path)
    finally:
        document.close()


class TestOpenPdf(unittest.TestCase):
    def test_missing_file_raises_a_clear_error(self) -> None:
        missing = Path(tempfile.gettempdir()) / "document_enhancer_missing_scan.pdf"
        with self.assertRaises(PdfNotFoundError) as caught:
            open_pdf(missing)
        self.assertIn(str(missing), str(caught.exception))

    def test_folder_path_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(InvalidPdfError):
                open_pdf(folder)

    def test_empty_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty.pdf"
            path.write_bytes(b"")
            with self.assertRaises(InvalidPdfError) as caught:
                open_pdf(path)
            self.assertIn("empty", str(caught.exception).lower())

    def test_damaged_pdf_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "damaged.pdf"
            path.write_bytes(b"%PDF-1.7 this is not a complete PDF")
            with self.assertRaises(InvalidPdfError):
                open_pdf(path)

    def test_text_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "notes.pdf"
            path.write_text("This is plain text, not a PDF.", encoding="utf-8")
            with self.assertRaises(InvalidPdfError):
                open_pdf(path)

    def test_password_protected_pdf_is_rejected_and_closed(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "secret.pdf"
            document = pymupdf.open()
            document.new_page(width=100, height=100)
            document.save(
                path,
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                owner_pw="owner",
                user_pw="secret",
            )
            document.close()
            with self.assertRaises(InvalidPdfError) as caught:
                open_pdf(path)
            self.assertIn("password", str(caught.exception).lower())

    def test_valid_pdf_reports_page_count_and_closes(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.pdf"
            _write_colored_pdf(path)
            original = path.read_bytes()
            with open_pdf(path) as pdf:
                self.assertFalse(pdf.closed)
                self.assertEqual(pdf.page_count, 3)
            self.assertTrue(pdf.closed)
            self.assertEqual(path.read_bytes(), original)
            with self.assertRaises(Exception):
                _ = pdf.page_count


class TestRenderPdf(unittest.TestCase):
    def test_pages_are_rgb_and_keep_order_proportions_and_default_dpi(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.pdf"
            _write_colored_pdf(path)
            original = path.read_bytes()
            rendered = render_pdf_file(path)

            self.assertEqual(rendered.dpi, DEFAULT_DPI)
            self.assertEqual(len(rendered.pages), 3)
            self.assertEqual([page.page_number for page in rendered.pages], [1, 2, 3])
            # Red, then green, then blue: the center pixel shows page order.
            expected_colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
            expected_points = [(200, 400), (300, 300), (400, 200)]
            for page, color, (width_points, height_points) in zip(
                rendered.pages, expected_colors, expected_points
            ):
                self.assertEqual(page.image.shape[2], 3)
                self.assertEqual(page.image.dtype.name, "uint8")
                center = page.image[page.height // 2, page.width // 2]
                self.assertEqual(tuple(int(value) for value in center), color)
                self.assertEqual(page.width_points, width_points)
                self.assertEqual(page.height_points, height_points)
                self.assertAlmostEqual(
                    page.width / page.width_points,
                    page.height / page.height_points,
                    places=2,
                )
                self.assertGreater(page.width, width_points)
            self.assertEqual(path.read_bytes(), original)

    def test_dpi_changes_the_pixel_size(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.pdf"
            _write_colored_pdf(path)
            low = render_pdf_file(path, dpi=72)
            high = render_pdf_file(path, dpi=144)
            self.assertEqual((low.pages[0].width, low.pages[0].height), (200, 400))
            self.assertEqual((high.pages[0].width, high.pages[0].height), (400, 800))

    def test_invalid_dpi_values_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.pdf"
            _write_colored_pdf(path)
            with open_pdf(path) as pdf:
                for bad_dpi in (0, -20, "300", None, True):
                    with self.assertRaises(InvalidDpiError):
                        render_pdf(pdf, dpi=bad_dpi)
                self.assertFalse(pdf.closed)

    def test_empty_pdf_is_rejected_and_closed(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty.pdf"
            path.write_bytes(EMPTY_PDF)
            with open_pdf(path) as pdf:
                with self.assertRaises(EmptyPdfError):
                    render_pdf(pdf)
            self.assertTrue(pdf.closed)


class TestSaveRenderedPages(unittest.TestCase):
    def test_pages_are_saved_in_order_without_touching_other_files(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            folder_path = Path(folder)
            pdf_path = folder_path / "scan.pdf"
            _write_colored_pdf(pdf_path)
            original = pdf_path.read_bytes()
            output_dir = folder_path / "rendered"
            notes = output_dir / "notes.txt"
            output_dir.mkdir()
            notes.write_text("leave this file alone", encoding="utf-8")
            leftover = output_dir / "page_009.png"
            Image.new("RGB", (4, 4), (1, 2, 3)).save(leftover)

            rendered = render_pdf_file(pdf_path, dpi=72)
            saved = save_rendered_pages(rendered, output_dir)

            self.assertEqual(
                [path.name for path in saved],
                ["page_001.png", "page_002.png", "page_003.png"],
            )
            self.assertTrue(all(path.is_file() for path in saved))
            self.assertEqual(notes.read_text(encoding="utf-8"), "leave this file alone")
            self.assertTrue(leftover.is_file())
            reloaded = Image.open(saved[0]).convert("RGB")
            self.assertEqual(reloaded.size, (200, 400))
            self.assertEqual(reloaded.getpixel((100, 200)), (255, 0, 0))
            self.assertEqual(pdf_path.read_bytes(), original)

    def test_output_folder_is_created(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            folder_path = Path(folder)
            pdf_path = folder_path / "scan.pdf"
            _write_colored_pdf(pdf_path)
            output_dir = folder_path / "new" / "pages"
            rendered = render_pdf_file(pdf_path, dpi=72)
            saved = save_rendered_pages(rendered, output_dir)
            self.assertTrue(output_dir.is_dir())
            self.assertEqual(saved[0].parent, output_dir.resolve())

    def test_a_file_blocking_the_output_folder_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            folder_path = Path(folder)
            pdf_path = folder_path / "scan.pdf"
            _write_colored_pdf(pdf_path)
            blocker = folder_path / "not_a_folder"
            blocker.write_text("file", encoding="utf-8")
            rendered = render_pdf_file(pdf_path, dpi=72)
            with self.assertRaises(PdfStorageError):
                save_rendered_pages(rendered, blocker)
            self.assertEqual(blocker.read_text(encoding="utf-8"), "file")


if __name__ == "__main__":
    unittest.main()
