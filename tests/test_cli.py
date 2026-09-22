"""Tests for command behavior and user-facing terminal output."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from grounded_search.cli import build_parser, main


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_BENCHMARK = (
    PROJECT_ROOT
    / "src"
    / "grounded_search"
    / "benchmark_data"
    / "general_software_engineering.json"
)


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        self.documents = self.root / "documents"
        self.documents.mkdir()
        self.index_path = self.root / "index.json"
        (self.documents / "resume.md").write_text(
            "# Experience\nBuilt a Python deployment service.\n\n"
            "# Skills\nPython Docker Linux",
            encoding="utf-8",
        )

    def run_cli(self, *arguments: str) -> tuple[int, str, str]:
        standard_output = io.StringIO()
        standard_error = io.StringIO()
        with redirect_stdout(standard_output), redirect_stderr(standard_error):
            exit_code = main(arguments)
        return exit_code, standard_output.getvalue(), standard_error.getvalue()

    def build_index(self) -> None:
        exit_code, _, error = self.run_cli(
            "build",
            "--documents",
            str(self.documents),
            "--index",
            str(self.index_path),
        )
        self.assertEqual(exit_code, 0, error)

    def test_build_command_prints_corpus_counts(self) -> None:
        exit_code, output, error = self.run_cli(
            "build",
            "--documents",
            str(self.documents),
            "--index",
            str(self.index_path),
        )

        self.assertEqual(exit_code, 0)
        self.assertEqual(error, "")
        self.assertIn(f"Index written to: {self.index_path}", output)
        self.assertIn("Documents: 1", output)
        self.assertIn("Sections: 2", output)
        self.assertIn("Chunks: 2", output)

    def test_search_command_prints_scores_citation_and_evidence(self) -> None:
        self.build_index()

        exit_code, output, error = self.run_cli(
            "search",
            "Python deployment",
            "--index",
            str(self.index_path),
            "--limit",
            "1",
        )

        self.assertEqual(exit_code, 0)
        self.assertEqual(error, "")
        self.assertIn("1. resume.md (section: Experience)", output)
        self.assertIn("combined=", output)
        self.assertIn("tf-idf=", output)
        self.assertIn("bm25=", output)
        self.assertIn("Matched: python, deployment", output)
        self.assertIn("Built a Python deployment service.", output)

    def test_search_without_matching_terms_is_not_an_error(self) -> None:
        self.build_index()

        exit_code, output, error = self.run_cli(
            "search",
            "COBOL mainframe",
            "--index",
            str(self.index_path),
        )

        self.assertEqual(exit_code, 0)
        self.assertEqual(output, "No matching evidence found.\n")
        self.assertEqual(error, "")

    def test_inspect_command_lists_sources_and_statistics(self) -> None:
        self.build_index()

        exit_code, output, error = self.run_cli(
            "inspect",
            "--index",
            str(self.index_path),
        )

        self.assertEqual(exit_code, 0)
        self.assertEqual(error, "")
        self.assertIn("Sources: 1", output)
        self.assertIn("Chunks: 2", output)
        self.assertIn("Source files:\n  - resume.md", output)

    def test_expected_failure_uses_stderr_and_exit_code_two(self) -> None:
        missing_index = self.root / "missing.json"

        exit_code, output, error = self.run_cli(
            "inspect",
            "--index",
            str(missing_index),
        )

        self.assertEqual(exit_code, 2)
        self.assertEqual(output, "")
        self.assertIn("error: Index does not exist", error)

    def test_benchmark_command_prints_comparison_and_writes_json(self) -> None:
        report_path = self.root / "reports" / "benchmark.json"

        exit_code, output, error = self.run_cli(
            "benchmark",
            "--dataset",
            str(SHIPPED_BENCHMARK),
            "--runs",
            "1",
            "--warmup-runs",
            "0",
            "--output",
            str(report_path),
        )

        self.assertEqual(exit_code, 0, error)
        self.assertEqual(error, "")
        self.assertIn("Benchmark: General software engineering retrieval challenge", output)
        self.assertIn("Index build time:", output)
        self.assertIn("Peak traced Python memory:", output)
        self.assertIn("Strategy", output)
        self.assertIn("keyword", output)
        self.assertIn("hybrid", output)
        self.assertIn(f"JSON report written to: {report_path}", output)
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["format"], "grounded-search-benchmark")
        self.assertEqual(len(payload["strategies"]), 4)

    def test_serve_command_accepts_local_configuration(self) -> None:
        arguments = build_parser().parse_args(
            [
                "serve",
                "--documents",
                str(self.documents),
                "--index",
                str(self.index_path),
                "--port",
                "9000",
                "--max-words",
                "120",
                "--overlap-words",
                "20",
            ]
        )

        self.assertEqual(arguments.command, "serve")
        self.assertEqual(arguments.documents, self.documents)
        self.assertEqual(arguments.index, self.index_path)
        self.assertEqual(arguments.port, 9000)
        self.assertEqual(arguments.max_words, 120)
        self.assertEqual(arguments.overlap_words, 20)


if __name__ == "__main__":
    unittest.main()
