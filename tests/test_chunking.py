"""Tests for deterministic overlapping document chunks."""

import unittest

from grounded_search.chunking import chunk_section, chunk_sections
from grounded_search.models import DocumentSection


def make_section(text: str, *, source: str = "notes.txt") -> DocumentSection:
    return DocumentSection(
        source=source,
        location="document",
        text=text,
        metadata={"extension": ".txt"},
    )


class ChunkingTests(unittest.TestCase):
    def test_short_section_produces_one_chunk(self) -> None:
        section = make_section("one two three")

        chunks = chunk_section(section, max_words=5, overlap_words=2)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, section.text)
        self.assertEqual(chunks[0].word_start, 0)
        self.assertEqual(chunks[0].word_end, 3)
        self.assertEqual(chunks[0].word_count, 3)

    def test_chunks_repeat_the_configured_overlap(self) -> None:
        section = make_section("zero one two three four five six seven eight nine")

        chunks = chunk_section(section, max_words=6, overlap_words=2)

        self.assertEqual(
            [chunk.text for chunk in chunks],
            [
                "zero one two three four five",
                "four five six seven eight nine",
            ],
        )
        self.assertEqual(
            [(chunk.word_start, chunk.word_end) for chunk in chunks],
            [(0, 6), (4, 10)],
        )

    def test_chunk_ids_are_stable_but_content_sensitive(self) -> None:
        original = make_section("alpha beta gamma")
        changed = make_section("alpha beta delta")

        first_build = chunk_section(original, max_words=3, overlap_words=0)
        second_build = chunk_section(original, max_words=3, overlap_words=0)
        changed_build = chunk_section(changed, max_words=3, overlap_words=0)

        self.assertEqual(first_build[0].chunk_id, second_build[0].chunk_id)
        self.assertNotEqual(first_build[0].chunk_id, changed_build[0].chunk_id)

    def test_chunk_sections_preserves_order_and_copies_metadata(self) -> None:
        sections = [
            make_section("first source", source="a.txt"),
            make_section("second source", source="b.txt"),
        ]

        chunks = chunk_sections(sections, max_words=10, overlap_words=0)

        self.assertEqual([chunk.source for chunk in chunks], ["a.txt", "b.txt"])
        self.assertEqual(chunks[0].metadata, {"extension": ".txt"})
        self.assertIsNot(chunks[0].metadata, sections[0].metadata)

    def test_invalid_chunk_windows_are_rejected(self) -> None:
        invalid_windows = [(0, 0), (-1, 0), (5, -1), (5, 5), (5, 6)]
        for max_words, overlap_words in invalid_windows:
            with self.subTest(max_words=max_words, overlap_words=overlap_words):
                with self.assertRaises(ValueError):
                    chunk_section(
                        make_section("some words"),
                        max_words=max_words,
                        overlap_words=overlap_words,
                    )


if __name__ == "__main__":
    unittest.main()
