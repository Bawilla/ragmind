"""Entry-point shim: ``uvicorn api:app``.

The application lives in the ``rag`` package under ``src/``; this file keeps
the old import path working for Docker, Render and local runs.
"""

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from rag.api.app import app  # noqa: E402

__all__ = ["app"]
