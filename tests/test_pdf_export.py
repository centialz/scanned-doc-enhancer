"""Tests for exporting RGB page images to PDF and PDF round-trips."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pymupdf

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from document_enhancer.pdf import (  # noqa: E402
    InvalidDpiError,
    PdfExportError,
    export_images_to_pdf,
    open_pdf,
    render_pdf,
)
from document_enhancer.processing import (  # noqa: E402
    InvalidImageError,
    clean_config,
    enhance_image,
)

DEFAULT_EXPORT_DPI = 300.0
CUSTOM_EXPORT_DPI = 144.0


def _solid_pages() -> list[np.ndarray]:
    """Three differently sized solid-colour RGB pages in a known order."""
    return [
        np.full((200, 150, 3), (255, 0, 0), dtype=np.uint8),
        np.full((150, 250, 3), (0, 255, 0), dtype=np.uint8),
        np.full((100, 100, 3), (0, 0, 255), dtype=np.uint8),
    ]


COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]


def _write_source_scan_pdf(path: Path) -> None:
    """Create a two-page synthetic scan PDF for the end-to-end test."""
    document = pymupdf.open()
    try:
        for page_number in (1, 2):
            page = document.new_page(width=240, height=320)
            paper = (0.86, 0.86, 0.86)
            page.draw_rect(page.rect, color=paper, fill=paper, width=0)

            for x in range(0, 48, 8):
                shade = 0.55 + (x / 48.0) * 0.25
                colour = (shade, shade, shade)
                page.draw_rect(
                    pymupdf.Rect(x, 0, x + 8, 320),
                    color=colour,
                    fill=colour,
                    width=0,
                )

            ink = (0.1, 0.1, 0.1)
            for y in range(60, 190, 26):
                page.draw_rect(
                    pymupdf.Rect(65, y, 185, y + 10),
                    color=ink,
                    fill=ink,
                    width=0,
                )

            faint = (0.55, 0.55, 0.55)
            page.draw_rect(
                pymupdf.Rect(40, 250, 200, 252),
                color=faint,
                fill=faint,
                width=0,
            )

            mark = (0.75, 0.15, 0.15) if page_number == 1 else (0.15, 0.15, 0.75)
            page.draw_rect(
                pymupdf.Rect(170, 275, 215, 305),
                color=mark,
                fill=mark,
                width=0,
            )
        document.save(path)
    finally:
        document.close()


class TestExportImagesToPdf(unittest.TestCase):
    def test_exports_multi_page_pdf_in_order_at_default_dpi(self) -> None:
        images = _solid_pages()
        snapshots = [image.copy() for image in images]

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output_dir = root / "nested" / "deep"
            output_path = output_dir / "exported.pdf"
            unrelated = root / "notes.txt"
            unrelated.write_text("leave this file alone", encoding="utf-8")

            returned = export_images_to_pdf(images, output_path)

            self.assertEqual(returned, output_path.resolve())
            self.assertTrue(output_path.is_file())
            self.assertGreater(output_path.stat().st_size, 0)
            self.assertEqual(
                sorted(item.name for item in output_dir.iterdir()),
                ["exported.pdf"],
            )
            self.assertEqual(
                unrelated.read_text(encoding="utf-8"),
                "leave this file alone",
            )
            for image, snapshot in zip(images, snapshots):
                np.testing.assert_array_equal(image, snapshot)

            with open_pdf(output_path) as pdf:
                self.assertEqual(pdf.page_count, len(images))
                rendered = render_pdf(pdf)

            self.assertEqual(len(rendered.pages), len(images))
            self.assertEqual(
                [page.page_number for page in rendered.pages],
                [1, 2, 3],
            )
            for page, source, color in zip(rendered.pages, images, COLORS):
                height, width = source.shape[:2]
                self.assertEqual(page.dpi, DEFAULT_EXPORT_DPI)
                self.assertEqual(page.image.shape, source.shape)
                self.assertEqual(page.image.dtype, np.uint8)
                self.assertAlmostEqual(
                    page.width_points,
                    width * 72.0 / DEFAULT_EXPORT_DPI,
                    places=3,
                )
                self.assertAlmostEqual(
                    page.height_points,
                    height * 72.0 / DEFAULT_EXPORT_DPI,
                    places=3,
                )
                center = page.image[height // 2, width // 2]
                self.assertEqual(tuple(int(value) for value in center), color)

    def test_custom_dpi_changes_physical_page_dimensions(self) -> None:
        images = _solid_pages()[:2]

        with tempfile.TemporaryDirectory() as folder:
            output_path = Path(folder) / "custom_dpi.pdf"
            export_images_to_pdf(images, output_path, dpi=CUSTOM_EXPORT_DPI)

            with open_pdf(output_path) as pdf:
                self.assertEqual(pdf.page_count, 2)
                rendered = render_pdf(pdf, dpi=CUSTOM_EXPORT_DPI)

            for page, source, color in zip(rendered.pages, images, COLORS):
                height, width = source.shape[:2]
                self.assertEqual(page.image.shape, source.shape)
                self.assertAlmostEqual(
                    page.width_points,
                    width * 72.0 / CUSTOM_EXPORT_DPI,
                    places=3,
                )
                self.assertAlmostEqual(
                    page.height_points,
                    height * 72.0 / CUSTOM_EXPORT_DPI,
                    places=3,
                )
                center = page.image[height // 2, width // 2]
                self.assertEqual(tuple(int(value) for value in center), color)

            # Default DPI should produce visibly different physical sizes.
            default_path = Path(folder) / "default_dpi.pdf"
            export_images_to_pdf(images, default_path)
            with open_pdf(default_path) as pdf:
                default_rendered = render_pdf(pdf)
            self.assertAlmostEqual(
                default_rendered.pages[0].width_points,
                images[0].shape[1] * 72.0 / DEFAULT_EXPORT_DPI,
                places=3,
            )
            self.assertNotAlmostEqual(
                rendered.pages[0].width_points,
                default_rendered.pages[0].width_points,
                places=3,
            )

    def test_accepts_non_contiguous_rgb_arrays_without_mutating(self) -> None:
        base = np.zeros((20, 40, 3), dtype=np.uint8)
        base[:, :20] = (10, 20, 30)
        base[:, 20:] = (200, 100, 50)
        view = base[:, ::2]
        self.assertFalse(view.flags["C_CONTIGUOUS"])
        before = view.copy()

        with tempfile.TemporaryDirectory() as folder:
            output_path = Path(folder) / "view.pdf"
            export_images_to_pdf([view], output_path)
            np.testing.assert_array_equal(view, before)
            with open_pdf(output_path) as pdf:
                rendered = render_pdf(pdf)
            self.assertEqual(rendered.pages[0].image.shape, view.shape)

    def test_rejects_empty_image_sequences(self) -> None:
        empty_cases = [[], (), iter(()), None, "not an image sequence"]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for index, images in enumerate(empty_cases):
                with self.subTest(images=repr(images)):
                    output_path = root / f"empty_{index}.pdf"
                    with self.assertRaises(PdfExportError):
                        export_images_to_pdf(images, output_path)
                    self.assertFalse(output_path.exists())
                    self.assertFalse(output_path.parent != root)

    def test_rejects_invalid_images(self) -> None:
        valid = np.full((12, 16, 3), 120, dtype=np.uint8)
        invalid_cases = [
            [np.zeros((12, 16), dtype=np.uint8)],
            [np.zeros((12, 16, 3), dtype=np.float32)],
            [np.zeros((12, 16, 4), dtype=np.uint8)],
            [np.zeros((0, 16, 3), dtype=np.uint8)],
            [valid, "not an image"],
            [valid, np.zeros((12, 16), dtype=np.uint8)],
        ]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for index, images in enumerate(invalid_cases):
                with self.subTest(index=index):
                    output_path = root / "missing_parent" / f"invalid_{index}.pdf"
                    with self.assertRaises(InvalidImageError):
                        export_images_to_pdf(images, output_path)
                    self.assertFalse(output_path.exists())
                    self.assertFalse(output_path.parent.exists())

    def test_rejects_invalid_dpi(self) -> None:
        images = _solid_pages()[:1]
        invalid_dpis = [
            0,
            -1,
            -0.5,
            "300",
            None,
            True,
            False,
            float("nan"),
            float("inf"),
        ]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for index, dpi in enumerate(invalid_dpis):
                with self.subTest(dpi=repr(dpi)):
                    output_path = root / f"bad_dpi_{index}.pdf"
                    with self.assertRaises(InvalidDpiError):
                        export_images_to_pdf(images, output_path, dpi=dpi)
                    self.assertFalse(output_path.exists())

    def test_rejects_directory_output_paths(self) -> None:
        images = _solid_pages()[:1]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            existing_dir = root / "existing_folder"
            existing_dir.mkdir()
            with self.assertRaises(PdfExportError):
                export_images_to_pdf(images, existing_dir)
            with self.assertRaises(PdfExportError):
                export_images_to_pdf(images, root)
            self.assertEqual(list(existing_dir.iterdir()), [])

            for bad_output in (None, 123, ["not", "a", "path"]):
                with self.subTest(output=repr(bad_output)):
                    with self.assertRaises(PdfExportError):
                        export_images_to_pdf(images, bad_output)

    def test_end_to_end_pdf_processing_enhancement_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source_path = root / "source_scan.pdf"
            _write_source_scan_pdf(source_path)
            original_bytes = source_path.read_bytes()

            with open_pdf(source_path) as pdf:
                self.assertEqual(pdf.page_count, 2)
                rendered = render_pdf(pdf, dpi=72)
            self.assertTrue(pdf.closed)
            self.assertEqual(source_path.read_bytes(), original_bytes)

            enhanced_images = []
            for page in rendered.pages:
                source_before = page.image.copy()
                enhanced = enhance_image(page.image, clean_config())
                self.assertEqual(enhanced.shape, page.image.shape)
                self.assertEqual(enhanced.dtype, np.uint8)
                self.assertGreaterEqual(int(enhanced.min()), 0)
                self.assertLessEqual(int(enhanced.max()), 255)
                self.assertFalse(np.shares_memory(enhanced, page.image))
                np.testing.assert_array_equal(page.image, source_before)
                self.assertFalse(
                    np.array_equal(enhanced, page.image),
                    "Enhancement had no effect on the synthetic scan page",
                )
                enhanced_images.append(enhanced)

            export_path = root / "output" / "enhanced_document.pdf"
            returned = export_images_to_pdf(
                enhanced_images,
                export_path,
                dpi=72.0,
            )
            self.assertEqual(returned, export_path.resolve())
            self.assertTrue(export_path.is_file())
            self.assertEqual(source_path.read_bytes(), original_bytes)

            with open_pdf(export_path) as exported:
                self.assertEqual(exported.page_count, 2)
                exported_rendered = render_pdf(exported, dpi=72)
            self.assertEqual(
                [page.page_number for page in exported_rendered.pages],
                [1, 2],
            )
            for exported_page, enhanced in zip(
                exported_rendered.pages, enhanced_images
            ):
                self.assertEqual(exported_page.image.shape, enhanced.shape)
                self.assertEqual(exported_page.image.dtype, np.uint8)
                self.assertAlmostEqual(
                    exported_page.width_points,
                    enhanced.shape[1],
                    places=3,
                )
                self.assertAlmostEqual(
                    exported_page.height_points,
                    enhanced.shape[0],
                    places=3,
                )
                np.testing.assert_array_equal(exported_page.image, enhanced)

            self.assertTrue(root.exists())

        self.assertFalse(root.exists())


if __name__ == "__main__":
    unittest.main()
