"""Loopback-only HTTP interface for the local search pipeline."""

from __future__ import annotations

import base64
import binascii
import json
import os
import tempfile
import threading
from dataclasses import dataclass
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .chunking import DEFAULT_MAX_WORDS, DEFAULT_OVERLAP_WORDS
from .loaders import DocumentLoadError, SUPPORTED_EXTENSIONS, load_document
from .pipeline import (
    DEFAULT_DOCUMENTS_DIRECTORY,
    DEFAULT_INDEX_PATH,
    build_corpus,
    inspect_corpus,
    search_corpus,
)
from .storage import IndexFormatError


LOOPBACK_HOST = "127.0.0.1"
DEFAULT_WEB_PORT = 8765
MAX_REQUEST_BYTES = 32_768
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_UPLOAD_REQUEST_BYTES = 14 * 1024 * 1024

_STATIC_ROUTES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/assets/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/assets/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
_EXPECTED_ERRORS = (
    DocumentLoadError,
    IndexFormatError,
    FileNotFoundError,
    IsADirectoryError,
    NotADirectoryError,
    OSError,
    ValueError,
)
_DOCUMENTS_LOCK = threading.Lock()
_WINDOWS_RESERVED_NAMES = {
    "aux",
    "con",
    "nul",
    "prn",
    *(f"com{number}" for number in range(1, 10)),
    *(f"lpt{number}" for number in range(1, 10)),
}


class UploadConflictError(ValueError):
    """Raised when an upload would replace a file without permission."""


@dataclass(frozen=True, slots=True)
class WebConfig:
    """Filesystem and chunking configuration fixed when the server starts."""

    documents_directory: Path = DEFAULT_DOCUMENTS_DIRECTORY
    index_path: Path = DEFAULT_INDEX_PATH
    max_words: int = DEFAULT_MAX_WORDS
    overlap_words: int = DEFAULT_OVERLAP_WORDS


def create_server(
    config: WebConfig | None = None,
    *,
    host: str = LOOPBACK_HOST,
    port: int = DEFAULT_WEB_PORT,
) -> ThreadingHTTPServer:
    """Create, but do not start, a configured local HTTP server."""

    if host != LOOPBACK_HOST:
        raise ValueError(f"Web interface must bind to {LOOPBACK_HOST}")
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65_535:
        raise ValueError("port must be an integer between 0 and 65535")
    resolved_config = config or WebConfig()
    handler = _make_handler(resolved_config)
    return ThreadingHTTPServer((host, port), handler)


def serve(
    config: WebConfig | None = None,
    *,
    port: int = DEFAULT_WEB_PORT,
) -> None:
    """Run the browser interface until interrupted."""

    server = create_server(config, port=port)
    address, actual_port = server.server_address[:2]
    print(f"Grounded Search is available at http://{address}:{actual_port}")
    print("Press Ctrl+C to stop the local server.")
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        server.server_close()


def _make_handler(config: WebConfig) -> type[BaseHTTPRequestHandler]:
    class GroundedSearchHandler(BaseHTTPRequestHandler):
        server_version = "GroundedSearch/0.1"
        sys_version = ""

        def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
            route = urlsplit(self.path).path
            if route == "/api/status":
                self._handle_status()
                return
            static_asset = _STATIC_ROUTES.get(route)
            if static_asset is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Route not found"})
                return
            filename, content_type = static_asset
            self._send_bytes(HTTPStatus.OK, _read_asset(filename), content_type)

        def do_POST(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
            if self.headers.get("X-Grounded-Search") != "1":
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "Missing local request header"},
                )
                return
            if not self._origin_is_local():
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "Cross-origin requests are not allowed"},
                )
                return

            route = urlsplit(self.path).path
            try:
                maximum_bytes = (
                    MAX_UPLOAD_REQUEST_BYTES
                    if route == "/api/upload"
                    else MAX_REQUEST_BYTES
                )
                payload = self._read_json_object(maximum_bytes=maximum_bytes)
                if route == "/api/build":
                    self._handle_build(payload)
                elif route == "/api/upload":
                    self._handle_upload(payload)
                elif route == "/api/search":
                    self._handle_search(payload)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Route not found"})
            except UploadConflictError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
            except _EXPECTED_ERRORS as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def do_OPTIONS(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
            self._send_json(
                HTTPStatus.METHOD_NOT_ALLOWED,
                {"error": "Cross-origin requests are not supported"},
            )

        def _handle_status(self) -> None:
            if not config.index_path.is_file():
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ready": False,
                        "documents_directory": str(config.documents_directory),
                        "index_path": str(config.index_path),
                        "message": "Build the index to begin searching.",
                    },
                )
                return
            try:
                summary = inspect_corpus(config.index_path)
            except _EXPECTED_ERRORS as exc:
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ready": False,
                        "documents_directory": str(config.documents_directory),
                        "index_path": str(config.index_path),
                        "message": str(exc),
                    },
                )
                return
            self._send_json(
                HTTPStatus.OK,
                {
                    "ready": True,
                    "documents_directory": str(config.documents_directory),
                    "index_path": str(config.index_path),
                    "summary": {
                        "source_count": summary.source_count,
                        "chunk_count": summary.chunk_count,
                        "vocabulary_size": summary.vocabulary_size,
                        "average_chunk_tokens": summary.average_chunk_tokens,
                        "tokenizer_version": summary.tokenizer_version,
                        "sources": list(summary.sources),
                    },
                },
            )

        def _handle_build(self, payload: dict[str, Any]) -> None:
            if payload:
                raise ValueError("Build request does not accept fields")
            with _DOCUMENTS_LOCK:
                report = build_corpus(
                    config.documents_directory,
                    config.index_path,
                    max_words=config.max_words,
                    overlap_words=config.overlap_words,
                )
            self._send_json(
                HTTPStatus.OK,
                {
                    "message": "Index rebuilt successfully.",
                    "report": {
                        "document_count": report.document_count,
                        "section_count": report.section_count,
                        "chunk_count": report.chunk_count,
                        "vocabulary_size": report.vocabulary_size,
                        "max_words": report.max_words,
                        "overlap_words": report.overlap_words,
                    },
                },
            )

        def _handle_upload(self, payload: dict[str, Any]) -> None:
            allowed_fields = {"filename", "content_base64", "overwrite"}
            unexpected_fields = set(payload) - allowed_fields
            if unexpected_fields:
                unexpected = ", ".join(sorted(unexpected_fields))
                raise ValueError(f"Unexpected upload fields: {unexpected}")

            filename = payload.get("filename")
            content_base64 = payload.get("content_base64")
            overwrite = payload.get("overwrite", False)
            if not isinstance(filename, str):
                raise ValueError("filename must be a string")
            if not isinstance(content_base64, str):
                raise ValueError("content_base64 must be a string")
            if not isinstance(overwrite, bool):
                raise ValueError("overwrite must be true or false")

            report = _save_uploaded_document(
                config.documents_directory,
                filename=filename,
                content_base64=content_base64,
                overwrite=overwrite,
            )
            self._send_json(
                HTTPStatus.CREATED,
                {
                    "message": f"Saved {report.filename}.",
                    "file": {
                        "filename": report.filename,
                        "size_bytes": report.size_bytes,
                        "replaced": report.replaced,
                    },
                },
            )

        def _handle_search(self, payload: dict[str, Any]) -> None:
            allowed_fields = {"query", "limit", "min_score"}
            unexpected_fields = set(payload) - allowed_fields
            if unexpected_fields:
                unexpected = ", ".join(sorted(unexpected_fields))
                raise ValueError(f"Unexpected search fields: {unexpected}")

            query = payload.get("query")
            if not isinstance(query, str):
                raise ValueError("query must be a string")
            limit = payload.get("limit", 5)
            min_score = payload.get("min_score", 0.0)
            results = search_corpus(
                query,
                config.index_path,
                limit=limit,
                min_score=min_score,
            )
            self._send_json(
                HTTPStatus.OK,
                {
                    "query": query,
                    "result_count": len(results),
                    "results": [
                        {
                            "rank": result.rank,
                            "score": result.score,
                            "tfidf_score": result.tfidf_score,
                            "bm25_score": result.bm25_score,
                            "matched_terms": list(result.matched_terms),
                            "citation": result.citation,
                            "chunk": {
                                "chunk_id": result.chunk.chunk_id,
                                "source": result.chunk.source,
                                "location": result.chunk.location,
                                "text": result.chunk.text,
                                "metadata": result.chunk.metadata,
                            },
                        }
                        for result in results
                    ],
                },
            )

        def _read_json_object(self, *, maximum_bytes: int) -> dict[str, Any]:
            content_type = self.headers.get_content_type()
            if content_type != "application/json":
                raise ValueError("Request Content-Type must be application/json")
            length_header = self.headers.get("Content-Length")
            if length_header is None:
                raise ValueError("Request Content-Length is required")
            try:
                content_length = int(length_header)
            except ValueError as exc:
                raise ValueError("Request Content-Length must be an integer") from exc
            if not 0 <= content_length <= maximum_bytes:
                raise ValueError(f"Request body cannot exceed {maximum_bytes} bytes")
            try:
                value = json.loads(self.rfile.read(content_length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("Request body must be valid UTF-8 JSON") from exc
            if not isinstance(value, dict):
                raise ValueError("Request JSON must be an object")
            return value

        def _origin_is_local(self) -> bool:
            origin = self.headers.get("Origin")
            if not origin:
                return True
            parsed = urlsplit(origin)
            return parsed.scheme == "http" and parsed.hostname in {
                LOOPBACK_HOST,
                "localhost",
                "::1",
            }

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, body, "application/json; charset=utf-8")

        def _send_bytes(
            self,
            status: HTTPStatus,
            body: bytes,
            content_type: str,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", _content_security_policy())
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            """Keep routine browser requests out of the terminal."""

    return GroundedSearchHandler


@dataclass(frozen=True, slots=True)
class UploadReport:
    filename: str
    size_bytes: int
    replaced: bool


def _save_uploaded_document(
    documents_directory: Path,
    *,
    filename: str,
    content_base64: str,
    overwrite: bool,
) -> UploadReport:
    safe_filename = _validate_upload_filename(filename)
    try:
        content = base64.b64decode(content_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Uploaded content is not valid base64") from exc
    if not content:
        raise ValueError("Uploaded file cannot be empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Uploaded file cannot exceed {MAX_UPLOAD_BYTES} bytes")

    documents_directory = Path(documents_directory)
    documents_directory.mkdir(parents=True, exist_ok=True)
    resolved_directory = documents_directory.resolve()
    destination = resolved_directory / safe_filename
    temporary_path: Path | None = None

    with _DOCUMENTS_LOCK:
        replaced = destination.exists()
        if replaced and not overwrite:
            raise UploadConflictError(
                f"{safe_filename} already exists; enable replacement to overwrite it"
            )
        if replaced and not destination.is_file():
            raise ValueError(f"Upload destination is not a file: {safe_filename}")

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".__upload-",
                suffix=Path(safe_filename).suffix.lower(),
                dir=resolved_directory,
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(content)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            load_document(temporary_path, source_name=safe_filename)
            os.replace(temporary_path, destination)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    return UploadReport(
        filename=safe_filename,
        size_bytes=len(content),
        replaced=replaced,
    )


def _validate_upload_filename(filename: str) -> str:
    if not filename or filename != filename.strip():
        raise ValueError("filename cannot be empty or have surrounding whitespace")
    if len(filename) > 255:
        raise ValueError("filename cannot exceed 255 characters")
    if filename in {".", ".."} or "/" in filename or "\\" in filename:
        raise ValueError("filename must be a basename without directory components")
    if any(character in '<>:"|?*' or ord(character) < 32 for character in filename):
        raise ValueError("filename contains characters that are unsafe on Windows")
    if filename.endswith((".", " ")):
        raise ValueError("filename cannot end with a dot or space")

    path = Path(filename)
    if path.stem.casefold() in _WINDOWS_RESERVED_NAMES:
        raise ValueError("filename uses a reserved Windows device name")
    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported upload type {extension!r}; expected one of: {supported}")
    return filename


@lru_cache(maxsize=3)
def _read_asset(filename: str) -> bytes:
    resource = files("grounded_search").joinpath("web_assets", filename)
    return resource.read_bytes()


def _content_security_policy() -> str:
    return "; ".join(
        (
            "default-src 'self'",
            "script-src 'self'",
            "style-src 'self'",
            "connect-src 'self'",
            "img-src 'self' data:",
            "base-uri 'none'",
            "form-action 'self'",
            "frame-ancestors 'none'",
        )
    )
