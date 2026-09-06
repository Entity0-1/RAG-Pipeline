"""Tests for the records shared between pipeline stages."""

import unittest

from grounded_search.models import Chunk, DocumentSection


class ModelTests(unittest.TestCase):
    def test_document_section_rejects_blank_required_fields(self) -> None:
        with self.assertRaisesRegex(ValueError, "source"):
            DocumentSection(source=" ", location="document", text="Useful text")

        with self.assertRaisesRegex(ValueError, "location"):
            DocumentSection(source="notes.txt", location=" ", text="Useful text")

        with self.assertRaisesRegex(ValueError, "text"):
            DocumentSection(source="notes.txt", location="document", text="\n")

    def test_chunk_reports_word_count_and_citation(self) -> None:
        chunk = Chunk(
            chunk_id="chunk_example",
            source="resume.pdf",
            location="page 2",
            text="built a search service",
            chunk_index=1,
            word_start=30,
            word_end=34,
        )

        self.assertEqual(chunk.word_count, 4)
        self.assertEqual(chunk.citation, "resume.pdf (page 2)")

    def test_chunk_rejects_invalid_word_ranges(self) -> None:
        for word_start, word_end in [(-1, 2), (3, 3), (4, 3)]:
            with self.subTest(word_start=word_start, word_end=word_end):
                with self.assertRaisesRegex(ValueError, "word range"):
                    Chunk(
                        chunk_id="chunk_invalid",
                        source="notes.txt",
                        location="document",
                        text="some text",
                        chunk_index=0,
                        word_start=word_start,
                        word_end=word_end,
                    )


if __name__ == "__main__":
    unittest.main()
