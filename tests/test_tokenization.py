"""Tests for deterministic model-free tokenization."""

import unittest

from grounded_search.tokenization import normalize_text, tokenize


class TokenizationTests(unittest.TestCase):
    def test_normalization_is_unicode_aware_and_case_insensitive(self) -> None:
        self.assertEqual(normalize_text("Ｐｙｔｈｏｎ Developer’s TOOL"), "python developer tool")

    def test_technical_terms_keep_meaningful_punctuation(self) -> None:
        text = "C++ C# .NET ASP.NET Node.js CI/CD end-to-end"

        self.assertEqual(
            tokenize(text),
            ["c++", "c#", ".net", "asp.net", "node.js", "ci/cd", "end-to-end"],
        )

    def test_common_words_are_not_removed(self) -> None:
        self.assertEqual(tokenize("Go to production"), ["go", "to", "production"])

    def test_punctuation_separates_ordinary_words(self) -> None:
        self.assertEqual(tokenize("Python, SQL; APIs!"), ["python", "sql", "apis"])

    def test_non_string_input_is_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "expects a string"):
            tokenize(42)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
