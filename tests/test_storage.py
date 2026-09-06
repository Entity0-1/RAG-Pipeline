"""Tests for durable and validated JSON index persistence."""

import json
import tempfile
import unittest
from pathlib import Path

from grounded_search.indexing import build_index
from grounded_search.models import Chunk
from grounded_search.storage import IndexFormatError, load_index, save_index


def make_index():
    chunks = [
        Chunk(
            chunk_id="chunk_a",
            source="résumé.md",
            location="section: Skills",
            text="Python APIs and SQL",
            chunk_index=0,
            word_start=0,
            word_end=4,
            metadata={"extension": ".md", "priority": 1, "reviewed": True},
        ),
        Chunk(
            chunk_id="chunk_b",
            source="project.txt",
            location="document",
            text="Local search with Python",
            chunk_index=0,
            word_start=0,
            word_end=4,
            metadata={"extension": ".txt"},
        ),
    ]
    return build_index(chunks)


class StorageTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        self.path = self.root / "nested" / "search-index.json"

    def test_index_round_trip_preserves_all_data(self) -> None:
        original = make_index()

        save_index(original, self.path)
        restored = load_index(self.path)

        self.assertEqual(restored, original)
        self.assertTrue(self.path.is_file())
        self.assertEqual(list(self.path.parent.glob("*.tmp")), [])

        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(payload["format"], "grounded-search-index")
        self.assertEqual(payload["summary"]["document_count"], 2)
        self.assertEqual(payload["summary"]["vocabulary_size"], 7)

    def test_invalid_json_is_rejected(self) -> None:
        self.path.parent.mkdir(parents=True)
        self.path.write_text("{not JSON", encoding="utf-8")

        with self.assertRaisesRegex(IndexFormatError, "valid UTF-8 JSON"):
            load_index(self.path)

    def test_incompatible_schema_is_rejected(self) -> None:
        save_index(make_index(), self.path)
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        payload["schema_version"] = 999
        self.path.write_text(json.dumps(payload), encoding="utf-8")

        with self.assertRaisesRegex(IndexFormatError, "schema version"):
            load_index(self.path)

    def test_incompatible_tokenizer_is_rejected(self) -> None:
        save_index(make_index(), self.path)
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        payload["tokenizer_version"] = 999
        self.path.write_text(json.dumps(payload), encoding="utf-8")

        with self.assertRaisesRegex(IndexFormatError, "rebuild the index"):
            load_index(self.path)

    def test_corrupted_posting_is_rejected(self) -> None:
        save_index(make_index(), self.path)
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        payload["postings"]["python"][0][1] = 0
        self.path.write_text(json.dumps(payload), encoding="utf-8")

        with self.assertRaisesRegex(IndexFormatError, "term_frequency"):
            load_index(self.path)

    def test_incorrect_summary_is_rejected(self) -> None:
        save_index(make_index(), self.path)
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        payload["summary"]["document_count"] = 200
        self.path.write_text(json.dumps(payload), encoding="utf-8")

        with self.assertRaisesRegex(IndexFormatError, "summary document count"):
            load_index(self.path)

    def test_missing_index_uses_standard_file_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_index(self.path)


if __name__ == "__main__":
    unittest.main()
