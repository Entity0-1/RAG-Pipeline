"""Integration tests for the loopback HTTP interface."""

import base64
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from grounded_search.web import WebConfig, create_server


class WebTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        self.documents = self.root / "documents"
        self.documents.mkdir()
        self.index_path = self.root / "index" / "search.json"
        (self.documents / "knowledge.md").write_text(
            "# Backend\nPython API deployment service.\n\n"
            "# Frontend\nReact TypeScript interface.",
            encoding="utf-8",
        )

        self.server = create_server(
            WebConfig(
                documents_directory=self.documents,
                index_path=self.index_path,
                max_words=20,
                overlap_words=3,
            ),
            port=0,
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address[:2]
        self.base_url = f"http://{host}:{port}"
        self.addCleanup(self.stop_server)

    def stop_server(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(
        self,
        path: str,
        *,
        method: str = "GET",
        payload: object | None = None,
        local_header: bool = True,
        origin: str | None = None,
    ) -> tuple[int, dict, object]:
        headers: dict[str, str] = {}
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if method == "POST" and local_header:
            headers["X-Grounded-Search"] = "1"
        if origin is not None:
            headers["Origin"] = origin
        request = Request(
            f"{self.base_url}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        try:
            response = urlopen(request, timeout=3)
        except HTTPError as exc:
            body = json.loads(exc.read().decode("utf-8"))
            return exc.code, body, exc.headers
        with response:
            body = json.loads(response.read().decode("utf-8"))
            return response.status, body, response.headers

    def test_status_build_and_search_end_to_end(self) -> None:
        status, before, _ = self.request("/api/status")
        self.assertEqual(status, 200)
        self.assertFalse(before["ready"])

        status, built, _ = self.request("/api/build", method="POST", payload={})
        self.assertEqual(status, 200)
        self.assertEqual(built["report"]["document_count"], 1)
        self.assertEqual(built["report"]["chunk_count"], 2)

        status, after, _ = self.request("/api/status")
        self.assertEqual(status, 200)
        self.assertTrue(after["ready"])
        self.assertEqual(after["summary"]["sources"], ["knowledge.md"])

        status, searched, _ = self.request(
            "/api/search",
            method="POST",
            payload={"query": "Python deployment", "limit": 1, "min_score": 0},
        )
        self.assertEqual(status, 200)
        self.assertEqual(searched["result_count"], 1)
        self.assertEqual(searched["results"][0]["citation"], "knowledge.md (section: Backend)")
        self.assertIn("Python API deployment service.", searched["results"][0]["chunk"]["text"])

    def test_static_interface_has_security_headers(self) -> None:
        request = Request(f"{self.base_url}/")
        with urlopen(request, timeout=3) as response:
            body = response.read().decode("utf-8")
            self.assertEqual(response.status, 200)
            self.assertIn("Grounded Search", body)
            self.assertIn("id=\"search-form\"", body)
            self.assertIn("id=\"file-upload\"", body)
            self.assertEqual(response.headers["X-Frame-Options"], "DENY")
            self.assertIn("default-src 'self'", response.headers["Content-Security-Policy"])

    def test_upload_saves_document_then_build_makes_it_searchable(self) -> None:
        content = b"Rust ownership prevents data races in concurrent systems."
        status, uploaded, _ = self.request(
            "/api/upload",
            method="POST",
            payload={
                "filename": "systems.txt",
                "content_base64": base64.b64encode(content).decode("ascii"),
                "overwrite": False,
            },
        )

        self.assertEqual(status, 201)
        self.assertEqual(uploaded["file"]["filename"], "systems.txt")
        self.assertEqual(uploaded["file"]["size_bytes"], len(content))
        self.assertFalse(uploaded["file"]["replaced"])
        self.assertEqual((self.documents / "systems.txt").read_bytes(), content)
        self.assertFalse(self.index_path.exists())

        status, built, _ = self.request("/api/build", method="POST", payload={})
        self.assertEqual(status, 200)
        self.assertEqual(built["report"]["document_count"], 2)

        status, searched, _ = self.request(
            "/api/search",
            method="POST",
            payload={"query": "ownership data races", "limit": 3, "min_score": 0},
        )
        self.assertEqual(status, 200)
        self.assertEqual(searched["results"][0]["chunk"]["source"], "systems.txt")

    def test_upload_requires_explicit_permission_to_replace_existing_file(self) -> None:
        original = (self.documents / "knowledge.md").read_bytes()
        replacement = b"# Replacement\nA newly uploaded document."
        payload = {
            "filename": "knowledge.md",
            "content_base64": base64.b64encode(replacement).decode("ascii"),
            "overwrite": False,
        }

        status, conflict, _ = self.request("/api/upload", method="POST", payload=payload)
        self.assertEqual(status, 409)
        self.assertIn("already exists", conflict["error"])
        self.assertEqual((self.documents / "knowledge.md").read_bytes(), original)

        payload["overwrite"] = True
        status, uploaded, _ = self.request("/api/upload", method="POST", payload=payload)
        self.assertEqual(status, 201)
        self.assertTrue(uploaded["file"]["replaced"])
        self.assertEqual((self.documents / "knowledge.md").read_bytes(), replacement)

    def test_upload_rejects_path_traversal_and_unsupported_types(self) -> None:
        encoded = base64.b64encode(b"not allowed").decode("ascii")

        status, traversal, _ = self.request(
            "/api/upload",
            method="POST",
            payload={"filename": "../escape.txt", "content_base64": encoded},
        )
        self.assertEqual(status, 400)
        self.assertIn("basename", traversal["error"])
        self.assertFalse((self.root / "escape.txt").exists())

        status, unsupported, _ = self.request(
            "/api/upload",
            method="POST",
            payload={"filename": "program.exe", "content_base64": encoded},
        )
        self.assertEqual(status, 400)
        self.assertIn("Unsupported upload type", unsupported["error"])
        self.assertFalse((self.documents / "program.exe").exists())

    def test_upload_validates_content_before_replacing_a_file(self) -> None:
        original = (self.documents / "knowledge.md").read_bytes()
        invalid_utf8 = base64.b64encode(b"\xff\xfe").decode("ascii")

        status, payload, _ = self.request(
            "/api/upload",
            method="POST",
            payload={
                "filename": "knowledge.md",
                "content_base64": invalid_utf8,
                "overwrite": True,
            },
        )

        self.assertEqual(status, 400)
        self.assertIn("not valid UTF-8", payload["error"])
        self.assertEqual((self.documents / "knowledge.md").read_bytes(), original)
        self.assertEqual(list(self.documents.glob(".__upload-*")), [])

    def test_post_requires_local_request_header(self) -> None:
        status, payload, _ = self.request(
            "/api/build",
            method="POST",
            payload={},
            local_header=False,
        )

        self.assertEqual(status, 403)
        self.assertIn("Missing local request header", payload["error"])

    def test_cross_origin_post_is_rejected(self) -> None:
        status, payload, _ = self.request(
            "/api/build",
            method="POST",
            payload={},
            origin="https://example.com",
        )

        self.assertEqual(status, 403)
        self.assertIn("Cross-origin", payload["error"])

    def test_invalid_search_payload_is_rejected(self) -> None:
        status, _, _ = self.request("/api/build", method="POST", payload={})
        self.assertEqual(status, 200)

        status, payload, _ = self.request(
            "/api/search",
            method="POST",
            payload={"query": "python", "unknown": True},
        )

        self.assertEqual(status, 400)
        self.assertIn("Unexpected search fields", payload["error"])

    def test_server_refuses_non_loopback_bindings(self) -> None:
        with self.assertRaisesRegex(ValueError, "must bind"):
            create_server(host="0.0.0.0", port=0)


if __name__ == "__main__":
    unittest.main()
