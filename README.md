# Document enhancer

Document enhancer improves the visual quality of scanned PDF documents, especially pages scanned with a phone. The long-term aim is enhancement comparable to a dedicated scanning app such as CamScanner.

This repository is the starting foundation. It does not enhance documents yet.

## What works today

- A small Python package you can start from the command line.
- Opening an existing PDF, without changing the original file.
- Rendering every page to an RGB image, at 300 DPI by default.
- Saving those pages as `page_001.png`, `page_002.png`, and so on.
- Tests for the libraries above and for PDF opening, rendering, and saving.

The command-line start message does not enhance a document yet. Image enhancement (lighting, sharpening, and similar) is not built.

## Planned later

These are future steps, not part of the current code:

- Automatic document boundary detection
- Perspective correction and page straightening
- Uneven lighting correction and background whitening
- Text clarity, noise reduction, and sharpening
- PDF reconstruction and export
- Possible AI enhancement, only after a separate technical and licensing review

## Project layout

```
Document enhancer/
├── .venv/                          # Local Python environment (not committed)
├── requirements.txt                # Libraries the app depends on
├── src/
│   └── document_enhancer/          # The importable application package
│       ├── __main__.py             # Starts the app: python -m document_enhancer
│       ├── main.py                 # The main() function
│       ├── processing/             # Future image enhancement steps
│       └── pdf/                    # Open a PDF and render its pages
└── tests/
    ├── test_imports.py             # Checks that required libraries import
    └── test_pdf_render.py          # Checks PDF opening, rendering, and saving
```

Python package names cannot contain spaces, so the folder inside `src` is named `document_enhancer`.

`processing` will hold image steps (lighting, sharpening, and similar). `pdf` opens a scanned PDF and renders its pages. PDF code uses `import pymupdf`.

## Render a PDF from Python

Set `PYTHONPATH` as shown under "Run the application", then:

```python
from document_enhancer.pdf import open_pdf, render_pdf, save_rendered_pages

with open_pdf("scan.pdf") as pdf:
    rendered = render_pdf(pdf)  # 300 DPI, or render_pdf(pdf, dpi=200)
    paths = save_rendered_pages(rendered, "output/rendered_pages")
```

`rendered.pages` holds the images in page order. Each `page.image` is a NumPy array of red, green, and blue pixels. `paths` contains `output/rendered_pages/page_001.png` and the following pages. The `with` statement closes the PDF. Files in the output folder other than these page images are left alone.

## Setup

Python 3.14 and a virtual environment are already in this folder. The environment should stay activated while you work. From PowerShell, in this folder:

```powershell
.\.venv\Scripts\Activate.ps1
```

The installed application libraries are listed in `requirements.txt`:

- NumPy
- OpenCV (`opencv-python`, imported as `cv2`)
- Pillow (imported as `PIL`)
- PyMuPDF (imported as `pymupdf`)

Do not install more packages until you decide you need them. If you ever need to reinstall these four:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the application

The package lives in `src`, so Python needs that folder on its search path. Set it for the current PowerShell window, then start the app:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m document_enhancer
```

You should see:

```
Document enhancer is ready.
No document was changed. Enhancement features are not built yet.
```

## Run the tests

Uses `unittest` from the Python standard library, so no test framework is required:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The test file adds `src` to the search path itself, so you do not need to set `PYTHONPATH` for the tests.
