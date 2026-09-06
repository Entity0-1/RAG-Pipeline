"""Deterministic, model-free tokenization for documents and search queries."""

from __future__ import annotations

import re
import unicodedata


TOKENIZER_VERSION = 1

# Keep punctuation that commonly carries meaning in technical terms: C++, C#,
# node.js, CI/CD, and end-to-end should each remain one searchable token.
_TOKEN_PATTERN = re.compile(
    r"\.net\b|[a-z0-9]+(?:[.+/#-][a-z0-9+#]+)*[+#]?",
    flags=re.IGNORECASE,
)
_POSSESSIVE = re.compile(r"(?<=\w)['’]s\b", flags=re.IGNORECASE)


def normalize_text(text: str) -> str:
    """Return a Unicode-normalized, case-insensitive representation of text."""

    normalized = unicodedata.normalize("NFKC", text).casefold()
    return _POSSESSIVE.sub("", normalized)


def tokenize(text: str) -> list[str]:
    """Extract searchable terms without using a learned tokenizer or stop list."""

    if not isinstance(text, str):
        raise TypeError("tokenize expects a string")
    return _TOKEN_PATTERN.findall(normalize_text(text))
