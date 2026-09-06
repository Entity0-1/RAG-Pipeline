"""Tests for inverted-index construction and consistency checks."""

import unittest

from grounded_search.indexing import Posting, SearchIndex, build_index
from grounded_search.models import Chunk


def make_chunk(chunk_id: str, text: str, *, chunk_index: int = 0) -> Chunk:
    word_count = len(text.split())
    return Chunk(
        chunk_id=chunk_id,
        source="notes.txt",
        location="document",
        text=text,
        chunk_index=chunk_index,
        word_start=0,
        word_end=word_count,
    )


class IndexingTests(unittest.TestCase):
    def test_build_index_records_frequencies_lengths_and_statistics(self) -> None:
        index = build_index(
            [
                make_chunk("chunk_1", "Python Python APIs"),
                make_chunk("chunk_2", "Python SQL", chunk_index=1),
            ]
        )

        self.assertEqual(index.document_count, 2)
        self.assertEqual(index.vocabulary_size, 3)
        self.assertEqual(index.document_lengths, (3, 2))
        self.assertEqual(index.average_document_length, 2.5)
        self.assertEqual(index.document_frequency("python"), 2)
        self.assertEqual(index.document_frequency("missing"), 0)
        self.assertEqual(
            index.postings["python"],
            (
                Posting(document_index=0, term_frequency=2),
                Posting(document_index=1, term_frequency=1),
            ),
        )
        self.assertEqual(list(index.postings), ["apis", "python", "sql"])

    def test_duplicate_chunk_ids_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate chunk IDs"):
            build_index(
                [
                    make_chunk("same", "first text"),
                    make_chunk("same", "second text"),
                ]
            )

    def test_chunk_without_searchable_terms_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "no searchable terms"):
            build_index([make_chunk("punctuation", "---")])

    def test_index_detects_inconsistent_document_lengths(self) -> None:
        chunk = make_chunk("chunk_1", "python python")

        with self.assertRaisesRegex(ValueError, "do not reproduce"):
            SearchIndex(
                chunks=(chunk,),
                postings={"python": (Posting(0, 2),)},
                document_lengths=(1,),
            )

    def test_posting_rejects_invalid_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "document_index"):
            Posting(document_index=-1, term_frequency=1)
        with self.assertRaisesRegex(ValueError, "term_frequency"):
            Posting(document_index=0, term_frequency=0)


if __name__ == "__main__":
    unittest.main()
