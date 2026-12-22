"""Check that the libraries this project needs can be imported."""

import sys
import unittest
from pathlib import Path

# Application code lives in the "src" folder, next to "tests".
# Add "src" to the module search path so this file can import the package
# without an extra install step.
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))


class TestRequiredLibraries(unittest.TestCase):
    """Each test fails if a required library is missing from the environment."""

    def test_numpy_imports(self) -> None:
        import numpy

        self.assertTrue(numpy.__version__)

    def test_opencv_imports(self) -> None:
        import cv2

        self.assertTrue(cv2.__version__)

    def test_pillow_imports(self) -> None:
        from PIL import Image

        self.assertTrue(Image.__version__)

    def test_pymupdf_imports(self) -> None:
        import pymupdf

        self.assertTrue(pymupdf.__doc__)

    def test_application_package_imports(self) -> None:
        import document_enhancer

        self.assertEqual(document_enhancer.__version__, "0.1.0")


if __name__ == "__main__":
    unittest.main()
