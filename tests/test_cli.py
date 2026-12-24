"""Tests for the document_enhancer command-line pipeline."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"


def _run_cli(*arguments: object, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run ``python -m document_enhancer`` with the project on PYTHONPATH."""
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(SRC_DIR) if not existing else str(SRC_DIR) + os.pathsep + existing
    )
    return subprocess.run(
        [sys.executable, "-m", "document_enhancer", *(str(arg) for arg in arguments)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )


def _write_source_pdf(path: Path) -> None:
    """Create a two-page synthetic scan PDF with visible marks on each page."""
    document = pymupdf.open()
    try:
        for page_number, accent in enumerate(
            ((0.75, 0.15, 0.15), (0.15, 0.15, 0.75)),
            start=1,
        ):
            page = document.new_page(width=180, height=240)
            paper = (0.88, 0.88, 0.88)
            page.draw_rect(page.rect, color=paper, fill=paper, width=0)

            ink = (0.12, 0.12, 0.12)
            for y in range(28, 170, 24):
                page.draw_rect(
                    pymupdf.Rect(25, y, 155, y + 8),
                    color=ink,
                    fill=ink,
                    width=0,
                )

            page.draw_rect(
                pymupdf.Rect(30, 190, 140, 210),
                color=accent,
                fill=accent,
                width=0,
            )
            page.insert_text(
                (30, 228),
                f"Page {page_number}",
                fontsize=10,
                color=(0.2, 0.2, 0.2),
            )
        document.save(path)
    finally:
        document.close()


class TestCli(unittest.TestCase):
    def test_zero_argument_invocation_succeeds_and_leaves_files_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            marker = root / "keep_me.txt"
            marker.write_bytes(b"original contents")
            before = {item.name: item.read_bytes() for item in root.iterdir()}

            result = _run_cli(cwd=root)

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Document enhancer is ready.", result.stdout)
            self.assertIn(
                "No document was changed. Enhancement features are not built yet.",
                result.stdout,
            )
            self.assertEqual(result.stderr, "")
            after = {item.name: item.read_bytes() for item in root.iterdir()}
            self.assertEqual(after, before)

    def test_full_pipeline_exports_enhanced_pdf_and_preserves_source(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source_scan.pdf"
            _write_source_pdf(source)
            original_bytes = source.read_bytes()
            output = root / "exports" / "enhanced.pdf"
            png_dir = root / "rendered_pngs"

            result = _run_cli(
                source,
                output,
                "--dpi",
                "150",
                "--preset",
                "high_contrast",
                "--temp-dir",
                png_dir,
                cwd=root,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, "")
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 0)
            self.assertEqual(source.read_bytes(), original_bytes)
            self.assertNotEqual(output.read_bytes(), original_bytes)

            pngs = sorted(item.name for item in png_dir.iterdir())
            self.assertEqual(pngs, ["page_001.png", "page_002.png"])
            for png_name in pngs:
                self.assertGreater((png_dir / png_name).stat().st_size, 0)

            with pymupdf.open(output) as exported:
                self.assertEqual(exported.page_count, 2)
                for page in exported:
                    self.assertGreater(page.rect.width, 0)
                    self.assertGreater(page.rect.height, 0)
                    self.assertAlmostEqual(
                        page.rect.width / page.rect.height,
                        180.0 / 240.0,
                        places=2,
                    )

    def test_invalid_preset_exits_non_zero(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source_scan.pdf"
            _write_source_pdf(source)
            output = root / "enhanced.pdf"

            result = _run_cli(
                source,
                output,
                "--preset",
                "sepia",
                cwd=root,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("invalid choice", result.stderr.lower())
            self.assertIn("sepia", result.stderr.lower())
            self.assertFalse(output.exists())

    def test_missing_input_pdf_exits_non_zero(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            missing = root / "does_not_exist.pdf"
            output = root / "enhanced.pdf"

            result = _run_cli(missing, output, cwd=root)

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("not found", result.stderr.lower())
            self.assertFalse(output.exists())

    def test_invalid_dpi_exits_non_zero(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source_scan.pdf"
            _write_source_pdf(source)
            original_bytes = source.read_bytes()

            for index, dpi_value in enumerate(
                ("0", "-72", "not-a-number", "nan", "inf")
            ):
                with self.subTest(dpi=dpi_value):
                    output = root / f"invalid_dpi_{index}.pdf"
                    result = _run_cli(
                        source,
                        output,
                        "--dpi",
                        dpi_value,
                        cwd=root,
                    )

                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("dpi", result.stderr.lower())
                    self.assertFalse(output.exists())
                    self.assertEqual(source.read_bytes(), original_bytes)


if __name__ == "__main__":
    unittest.main()
