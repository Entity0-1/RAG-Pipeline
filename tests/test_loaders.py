"""Tests for local document discovery and text extraction."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from grounded_search.loaders import (
    DocumentLoadError,
    discover_documents,
    load_directory,
    load_document,
)


class LoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)

    def test_discovery_is_recursive_filtered_and_sorted(self) -> None:
        (self.root / "nested").mkdir()
        (self.root / "zeta.txt").write_text("Zeta", encoding="utf-8")
        (self.root / "Alpha.md").write_text("# Alpha", encoding="utf-8")
        (self.root / "nested" / "beta.txt").write_text("Beta", encoding="utf-8")
        (self.root / "ignore.csv").write_text("not,supported", encoding="utf-8")

        documents = discover_documents(self.root)

        self.assertEqual(
            [path.relative_to(self.root).as_posix() for path in documents],
            ["Alpha.md", "nested/beta.txt", "zeta.txt"],
        )

    def test_text_loader_normalizes_whitespace(self) -> None:
        path = self.root / "notes.txt"
        path.write_text(
            "  First   line\r\n\r\n\r\nSecond line  ",
            encoding="utf-8",
        )

        sections = load_document(path)

        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].source, "notes.txt")
        self.assertEqual(sections[0].location, "document")
        self.assertEqual(sections[0].text, "First line\n\nSecond line")
        self.assertEqual(sections[0].metadata, {"extension": ".txt"})

    def test_markdown_loader_uses_headings_as_locations(self) -> None:
        path = self.root / "profile.md"
        path.write_text(
            "A short preface.\n\n# Experience\nBuilt search tools.\n\n"
            "## Skills\nPython and SQL.",
            encoding="utf-8",
        )

        sections = load_document(path)

        self.assertEqual(
            [section.location for section in sections],
            ["document", "section: Experience", "section: Skills"],
        )
        self.assertEqual(sections[1].text, "Experience\nBuilt search tools.")
        self.assertEqual(sections[2].text, "Skills\nPython and SQL.")

    def test_directory_loader_keeps_relative_source_paths(self) -> None:
        nested = self.root / "team"
        nested.mkdir()
        (nested / "guide.txt").write_text("Deployment guide", encoding="utf-8")

        sections = load_directory(self.root)

        self.assertEqual([section.source for section in sections], ["team/guide.txt"])

    def test_docx_loader_reads_headings_paragraphs_and_tables(self) -> None:
        try:
            import docx
        except ImportError:
            self.skipTest("python-docx is not installed")

        path = self.root / "project.docx"
        document = docx.Document()
        document.add_heading("Architecture", level=1)
        document.add_paragraph("The service uses a local index.")
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Language"
        table.cell(0, 1).text = "Python"
        document.save(path)

        sections = load_document(path)

        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].location, "section: Architecture")
        self.assertIn("The service uses a local index.", sections[0].text)
        self.assertIn("Language | Python", sections[0].text)

    def test_pdf_loader_preserves_original_page_numbers(self) -> None:
        path = self.root / "manual.pdf"
        path.write_bytes(b"reader is replaced during this unit test")
        fake_pages = [
            SimpleNamespace(extract_text=lambda: "First page"),
            SimpleNamespace(extract_text=lambda: "  "),
            SimpleNamespace(extract_text=lambda: "Third page"),
        ]
        fake_module = SimpleNamespace(
            PdfReader=lambda unused_path: SimpleNamespace(pages=fake_pages)
        )

        with patch.dict("sys.modules", {"pypdf": fake_module}):
            sections = load_document(path)

        self.assertEqual([section.location for section in sections], ["page 1", "page 3"])
        self.assertEqual([section.text for section in sections], ["First page", "Third page"])
        self.assertEqual(sections[1].metadata["page"], 3)

    def test_empty_text_documents_are_rejected(self) -> None:
        for filename in ["empty.txt", "empty.md"]:
            with self.subTest(filename=filename):
                path = self.root / filename
                path.write_text(" \n\n ", encoding="utf-8")

                with self.assertRaisesRegex(DocumentLoadError, "No extractable text"):
                    load_document(path)

    def test_unsupported_extension_is_rejected(self) -> None:
        path = self.root / "records.csv"
        path.write_text("name,value", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Unsupported document type"):
            load_document(path)


if __name__ == "__main__":
    unittest.main()
