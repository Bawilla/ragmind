"""Section-aware splitting: cut at headings first, then cap the size.

Academic PDFs number their sections ("3 Method", "4.2 Results") or use a few
standard unnumbered headings ("Abstract", "References"). We start a new piece
at every such heading line so chunks don't straddle two sections, then apply
the recursive splitter to cap each piece at ``chunk_size``. Pages stay the unit
of loading, so every chunk keeps an exact page number.
"""

from __future__ import annotations

import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

_NUMBERED = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2}){0,2}\.?|[A-H](?:\.\d{1,2}){0,2})\s+[A-Z][^\n]{2,80}$"
)
_NAMED = re.compile(
    r"^(?:abstract|introduction|related work|background|method(?:s|ology)?|experiments?|"
    r"results|discussion|conclusions?|limitations|acknowledg(?:e)?ments?|references|appendix)\b.{0,40}$",
    re.IGNORECASE,
)


def is_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 90 or line.endswith((".", ",", ";", ":")):
        return False
    if _NUMBERED.match(line):
        # reject lines that are mostly digits/math (table rows, equations)
        letters = sum(c.isalpha() for c in line)
        return letters >= 0.5 * len(line.replace(" ", ""))
    return bool(_NAMED.match(line))


def split_page_into_sections(text: str) -> list[tuple[str, str]]:
    """Return ``(heading, body)`` pieces for one page ("" heading = continuation)."""
    pieces: list[tuple[str, str]] = []
    heading = ""
    buf: list[str] = []
    for line in text.split("\n"):
        if is_heading(line) and buf:
            pieces.append((heading, "\n".join(buf).strip()))
            heading, buf = line.strip(), [line]
        else:
            if is_heading(line):
                heading = line.strip()
            buf.append(line)
    if buf:
        pieces.append((heading, "\n".join(buf).strip()))
    return [(h, b) for h, b in pieces if b]


def split_sections(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    capper = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    out: list[Document] = []
    current, current_source = "", None
    for doc in docs:
        if doc.metadata.get("source") != current_source:
            current, current_source = "", doc.metadata.get("source")
        for heading, body in split_page_into_sections(doc.page_content):
            if heading:
                current = heading
            meta = {**doc.metadata, "section": current}
            out.extend(capper.split_documents([Document(page_content=body, metadata=meta)]))
    return out
