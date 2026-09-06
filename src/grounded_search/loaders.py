"""Extract source-aware text from supported document formats."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

from .models import DocumentSection


SUPPORTED_EXTENSIONS = frozenset({".txt", ".md", ".pdf", ".docx"})
_MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$")


class DocumentLoadError(RuntimeError):
    """Raised when a supported document cannot be converted to usable text."""


def discover_documents(directory: Path, *, recursive: bool = True) -> list[Path]:
    """Return supported files from *directory* in deterministic path order."""

    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Document directory does not exist: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Expected a document directory: {directory}")

    candidates = directory.rglob("*") if recursive else directory.glob("*")
    documents = [
        path
        for path in candidates
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(documents, key=lambda path: path.as_posix().casefold())


def load_directory(directory: Path, *, recursive: bool = True) -> list[DocumentSection]:
    """Load every supported document beneath *directory*."""

    directory = Path(directory)
    sections: list[DocumentSection] = []
    for path in discover_documents(directory, recursive=recursive):
        source_name = path.relative_to(directory).as_posix()
        sections.extend(load_document(path, source_name=source_name))
    return sections


def load_documents(paths: Iterable[Path]) -> list[DocumentSection]:
    """Load an explicit sequence of document paths."""

    sections: list[DocumentSection] = []
    for path in paths:
        sections.extend(load_document(Path(path)))
    return sections


def load_document(path: Path, *, source_name: str | None = None) -> list[DocumentSection]:
    """Load one supported file while retaining citation metadata."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Document does not exist: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Expected a document file: {path}")

    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported document type {extension!r}; expected one of: {supported}")

    source = source_name or path.name
    try:
        if extension == ".txt":
            return _load_text(path, source)
        if extension == ".md":
            return _load_markdown(path, source)
        if extension == ".pdf":
            return _load_pdf(path, source)
        return _load_docx(path, source)
    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError(f"Could not load {path}: {exc}") from exc


def _read_utf8(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentLoadError(f"{path.name} is not valid UTF-8 text") from exc


def _normalise_text(text: str) -> str:
    """Normalize line endings and whitespace while keeping paragraph breaks."""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [" ".join(line.split()) for line in text.split("\n")]
    normalized: list[str] = []
    previous_was_blank = False
    for line in lines:
        is_blank = not line
        if is_blank and previous_was_blank:
            continue
        normalized.append(line)
        previous_was_blank = is_blank
    return "\n".join(normalized).strip()


def _require_text(path: Path, text: str) -> str:
    text = _normalise_text(text)
    if not text:
        raise DocumentLoadError(f"No extractable text was found in {path.name}")
    return text


def _load_text(path: Path, source: str) -> list[DocumentSection]:
    text = _require_text(path, _read_utf8(path))
    return [
        DocumentSection(
            source=source,
            location="document",
            text=text,
            metadata={"extension": ".txt"},
        )
    ]


def _load_markdown(path: Path, source: str) -> list[DocumentSection]:
    text = _require_text(path, _read_utf8(path))
    sections: list[DocumentSection] = []
    current_location = "document"
    buffer: list[str] = []

    def flush() -> None:
        section_text = _normalise_text("\n".join(buffer))
        if section_text:
            sections.append(
                DocumentSection(
                    source=source,
                    location=current_location,
                    text=section_text,
                    metadata={"extension": ".md"},
                )
            )

    for line in text.splitlines():
        match = _MARKDOWN_HEADING.match(line)
        if match:
            flush()
            heading = match.group(1).strip()
            current_location = f"section: {heading}"
            buffer = [heading]
        else:
            buffer.append(line)
    flush()

    if not sections:
        raise DocumentLoadError(f"No extractable text was found in {path.name}")
    return sections


def _load_pdf(path: Path, source: str) -> list[DocumentSection]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentLoadError(
            "PDF support requires the 'pypdf' dependency from pyproject.toml"
        ) from exc

    reader = PdfReader(str(path))
    sections: list[DocumentSection] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = _normalise_text(page.extract_text() or "")
        if text:
            sections.append(
                DocumentSection(
                    source=source,
                    location=f"page {page_number}",
                    text=text,
                    metadata={"extension": ".pdf", "page": page_number},
                )
            )

    if not sections:
        raise DocumentLoadError(
            f"No extractable text was found in {path.name}; it may be a scanned PDF"
        )
    return sections


def _load_docx(path: Path, source: str) -> list[DocumentSection]:
    try:
        from docx import Document
    except ImportError as exc:
        raise DocumentLoadError(
            "DOCX support requires the 'python-docx' dependency from pyproject.toml"
        ) from exc

    document = Document(str(path))
    if hasattr(document, "iter_inner_content"):
        items = document.iter_inner_content()
    else:  # Compatibility with older python-docx releases.
        items = iter([*document.paragraphs, *document.tables])

    sections: list[DocumentSection] = []
    current_location = "document"
    buffer: list[str] = []

    def flush() -> None:
        section_text = _normalise_text("\n".join(buffer))
        if section_text:
            sections.append(
                DocumentSection(
                    source=source,
                    location=current_location,
                    text=section_text,
                    metadata={"extension": ".docx"},
                )
            )

    for item in items:
        if hasattr(item, "rows"):
            for row in item.rows:
                cells = [" ".join(cell.text.split()) for cell in row.cells]
                row_text = " | ".join(cell for cell in cells if cell)
                if row_text:
                    buffer.append(row_text)
            continue

        paragraph_text = " ".join(item.text.split())
        if not paragraph_text:
            continue
        style_name = getattr(getattr(item, "style", None), "name", "") or ""
        if style_name.casefold().startswith("heading"):
            flush()
            current_location = f"section: {paragraph_text}"
            buffer = [paragraph_text]
        else:
            buffer.append(paragraph_text)
    flush()

    if not sections:
        raise DocumentLoadError(f"No extractable text was found in {path.name}")
    return sections
