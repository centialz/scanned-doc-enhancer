"""Lets you start the app with: python -m document_enhancer

The leading dot in ``from .main import main`` is a relative import. It means
"import main from this same package" (document_enhancer), not from some other
folder named main that might exist elsewhere on the computer.
"""

from .main import main

if __name__ == "__main__":
    raise SystemExit(main())
