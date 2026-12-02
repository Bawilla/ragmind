"""PDF loading and text cleaning."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from langchain_core.documents import Document


def read_manifest(path: Path) -> Iterator[tuple[str, str]]:
    """Yield ``(arxiv_id, filename)`` pairs from papers.txt (``#`` starts a comment)."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                arxiv_id, filename = line.split()[:2]
                yield arxiv_id, filename


def clean_text(text: str) -> str:
    """Light normalisation of PDF-extracted text.

    Removes NUL bytes, re-joins words hyphenated across line breaks
    ("retrie-\\nval" -> "retrieval") and collapses runs of spaces/tabs.
    Newlines are kept because the splitters use them as boundaries.
    """
    text = text.replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def load_pdf(path: Path, source_name: str | None = None, clean: bool = False) -> list[Document]:
    """Load a PDF as one Document per page.

    Metadata: ``source`` (file name, not the full path) and ``page`` (0-based,
    as PyPDF numbers pages).
    """
    from langchain_community.document_loaders import PyPDFLoader

    name = source_name or Path(path).name
    pages = PyPDFLoader(str(path)).load()
    docs: list[Document] = []
    for page in pages:
        text = clean_text(page.page_content) if clean else page.page_content
        docs.append(
            Document(
                page_content=text,
                metadata={"source": name, "page": int(page.metadata.get("page", 0))},
            )
        )
    return docs


def load_papers(
    papers_dir: Path, manifest: Path | None = None, clean: bool = False
) -> list[Document]:
    """Load every PDF in ``papers_dir`` (in manifest order when one is given)."""
    if manifest is not None and manifest.exists():
        names = [name for _, name in read_manifest(manifest)]
        paths = [papers_dir / n for n in names if (papers_dir / n).exists()]
    else:
        paths = sorted(papers_dir.glob("*.pdf"))
    if not paths:
        raise FileNotFoundError(f"No PDFs found in {papers_dir}")
    docs: list[Document] = []
    for p in paths:
        docs.extend(load_pdf(p, clean=clean))
    return docs
