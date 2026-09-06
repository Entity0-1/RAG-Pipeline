"""Command-line interface for building, inspecting, and searching a corpus."""

from __future__ import annotations

import argparse
import sys
import textwrap
from collections.abc import Sequence
from pathlib import Path

from .chunking import DEFAULT_MAX_WORDS, DEFAULT_OVERLAP_WORDS
from .loaders import DocumentLoadError, SUPPORTED_EXTENSIONS
from .pipeline import (
    DEFAULT_DOCUMENTS_DIRECTORY,
    DEFAULT_INDEX_PATH,
    build_corpus,
    inspect_corpus,
    search_corpus,
)
from .retrieval import (
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    DEFAULT_BM25_WEIGHT,
    DEFAULT_TFIDF_WEIGHT,
)
from .storage import IndexFormatError
from .web import DEFAULT_WEB_PORT, WebConfig, serve as serve_web


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser without reading process-global arguments."""

    parser = argparse.ArgumentParser(
        prog="grounded-search",
        description="Build and search a local, model-free document index.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    build_command = commands.add_parser(
        "build",
        help="build or replace an index from local documents",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    build_command.add_argument(
        "--documents",
        type=Path,
        default=DEFAULT_DOCUMENTS_DIRECTORY,
        help="directory containing source documents",
    )
    build_command.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help="JSON index destination",
    )
    build_command.add_argument(
        "--max-words",
        type=int,
        default=DEFAULT_MAX_WORDS,
        help="maximum words in each chunk",
    )
    build_command.add_argument(
        "--overlap-words",
        type=int,
        default=DEFAULT_OVERLAP_WORDS,
        help="words repeated between neighboring chunks",
    )
    build_command.add_argument(
        "--no-recursive",
        action="store_true",
        help="ignore documents in nested directories",
    )
    build_command.set_defaults(handler=_handle_build)

    search_command = commands.add_parser(
        "search",
        help="rank source excerpts for a query",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    search_command.add_argument("query", help="keywords or question to search for")
    search_command.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help="JSON index to search",
    )
    search_command.add_argument(
        "--limit",
        type=int,
        default=5,
        help="maximum number of results",
    )
    search_command.add_argument(
        "--min-score",
        type=float,
        default=0.0,
        help="minimum normalized combined score",
    )
    search_command.add_argument(
        "--tfidf-weight",
        type=float,
        default=DEFAULT_TFIDF_WEIGHT,
        help="relative TF-IDF contribution",
    )
    search_command.add_argument(
        "--bm25-weight",
        type=float,
        default=DEFAULT_BM25_WEIGHT,
        help="relative BM25 contribution",
    )
    search_command.add_argument(
        "--bm25-k1",
        type=float,
        default=DEFAULT_BM25_K1,
        help="BM25 term-frequency saturation",
    )
    search_command.add_argument(
        "--bm25-b",
        type=float,
        default=DEFAULT_BM25_B,
        help="BM25 document-length normalization",
    )
    search_command.set_defaults(handler=_handle_search)

    inspect_command = commands.add_parser(
        "inspect",
        help="show statistics and sources from an existing index",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    inspect_command.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help="JSON index to inspect",
    )
    inspect_command.set_defaults(handler=_handle_inspect)

    serve_command = commands.add_parser(
        "serve",
        help="run the local browser interface",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    serve_command.add_argument(
        "--documents",
        type=Path,
        default=DEFAULT_DOCUMENTS_DIRECTORY,
        help="directory watched when rebuilding the index",
    )
    serve_command.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help="JSON index used by the interface",
    )
    serve_command.add_argument(
        "--port",
        type=int,
        default=DEFAULT_WEB_PORT,
        help="loopback TCP port",
    )
    serve_command.add_argument(
        "--max-words",
        type=int,
        default=DEFAULT_MAX_WORDS,
        help="maximum words in chunks created by the rebuild button",
    )
    serve_command.add_argument(
        "--overlap-words",
        type=int,
        default=DEFAULT_OVERLAP_WORDS,
        help="words repeated between chunks created by the rebuild button",
    )
    serve_command.set_defaults(handler=_handle_serve)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return a process exit code."""

    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        return arguments.handler(arguments)
    except (
        DocumentLoadError,
        IndexFormatError,
        FileNotFoundError,
        IsADirectoryError,
        NotADirectoryError,
        OSError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _handle_build(arguments: argparse.Namespace) -> int:
    report = build_corpus(
        documents_directory=arguments.documents,
        index_path=arguments.index,
        max_words=arguments.max_words,
        overlap_words=arguments.overlap_words,
        recursive=not arguments.no_recursive,
    )
    print(f"Index written to: {report.index_path}")
    print(f"Documents: {report.document_count}")
    print(f"Sections: {report.section_count}")
    print(f"Chunks: {report.chunk_count}")
    print(f"Vocabulary terms: {report.vocabulary_size}")
    print(f"Chunk window: {report.max_words} words, {report.overlap_words} overlap")
    return 0


def _handle_search(arguments: argparse.Namespace) -> int:
    results = search_corpus(
        query=arguments.query,
        index_path=arguments.index,
        limit=arguments.limit,
        min_score=arguments.min_score,
        tfidf_weight=arguments.tfidf_weight,
        bm25_weight=arguments.bm25_weight,
        bm25_k1=arguments.bm25_k1,
        bm25_b=arguments.bm25_b,
    )
    if not results:
        print("No matching evidence found.")
        return 0

    for result in results:
        print(f"{result.rank}. {result.citation}")
        print(
            "   Scores: "
            f"combined={result.score:.4f}, "
            f"tf-idf={result.tfidf_score:.4f}, "
            f"bm25={result.bm25_score:.4f}"
        )
        print(f"   Matched: {', '.join(result.matched_terms)}")
        print(textwrap.indent(result.chunk.text, "   "))
        print()
    return 0


def _handle_inspect(arguments: argparse.Namespace) -> int:
    summary = inspect_corpus(arguments.index)
    print(f"Index: {arguments.index}")
    print(f"Sources: {summary.source_count}")
    print(f"Chunks: {summary.chunk_count}")
    print(f"Vocabulary terms: {summary.vocabulary_size}")
    print(f"Average chunk tokens: {summary.average_chunk_tokens:.2f}")
    print(f"Tokenizer version: {summary.tokenizer_version}")
    print("Source files:")
    for source in summary.sources:
        print(f"  - {source}")
    return 0


def _handle_serve(arguments: argparse.Namespace) -> int:
    config = WebConfig(
        documents_directory=arguments.documents,
        index_path=arguments.index,
        max_words=arguments.max_words,
        overlap_words=arguments.overlap_words,
    )
    try:
        serve_web(config, port=arguments.port)
    except KeyboardInterrupt:
        print("\nLocal server stopped.")
    return 0


def supported_extensions_text() -> str:
    """Return supported extensions for user-facing documentation or UIs."""

    return ", ".join(sorted(SUPPORTED_EXTENSIONS))
