"""Offline regression checks for ingestion and the MCP protocol surface."""
import asyncio
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ingest


class IngestionPolicyTests(unittest.TestCase):
    def test_builtin_deny_patterns_and_allowed_document(self):
        guard = ingest.Guard({}, {})
        for path in ("/documents/.env.local", "/documents/id_ed25519", "/documents/customer.csv",
                     "/documents/api-token.md", "/home/user/.aws/credentials"):
            with self.subTest(path=path):
                self.assertIsNotNone(guard.refuse_reason(path))
        self.assertIsNone(guard.refuse_reason("/documents/handbook.md"))

    def test_resolved_symlink_into_excluded_directory_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            excluded = root / "private"
            excluded.mkdir()
            (excluded / "notes.md").write_text("Private notes", encoding="utf-8")
            alias = root / "notes.md"
            alias.symlink_to(excluded / "notes.md")
            guard = ingest.Guard({"exclude": {"dirs": [str(excluded)]}}, {})
            self.assertIsNotNone(guard.refuse_reason(alias))
            self.assertIsNone(guard.refuse_reason(root / "private-other" / "notes.md"))

    def test_sensitive_screen_removes_matching_sentences(self):
        rx = ingest.sensitive_regex(["salary", r"re:\baccount\s+number\b"])
        text, removed = ingest.drop_sensitive(
            "Keep this sentence. Salary is confidential. Keep this too.\nAccount number: 123.", rx)
        self.assertEqual(removed, 2)
        self.assertEqual(text, "Keep this sentence. Keep this too.\n")

    def test_extract_text_strips_bom_and_preserves_content(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "handbook.md"
            path.write_text("\ufeffFirst paragraph\nSecond line", encoding="utf-8")
            self.assertEqual(ingest.extract(path), [(None, "First paragraph\nSecond line")])

    def test_chunking_retains_all_unique_passages(self):
        chunker = ingest.Chunker({"target_tokens": 24, "overlap_tokens": 4, "min_chars": 0})
        paragraphs = [f"Procedure {i}: check equipment carefully before using it." for i in range(8)]
        chunks = chunker("\n\n".join(paragraphs))
        self.assertGreater(len(chunks), 1)
        for paragraph in paragraphs:
            self.assertTrue(any(paragraph in chunk for chunk in chunks), paragraph)

    def test_date_override_takes_precedence_over_filename_and_mtime(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "schedule-2024-01-02.md"
            path.touch()
            self.assertEqual(ingest.doc_date(path, {path.name: "2025-03-04"}),
                             ("2025-03-04", "override"))
            self.assertEqual(ingest.doc_date(path, {}), ("2024-01-02", "file name"))


class MCPProtocolTests(unittest.TestCase):
    def test_stdio_initialization_lists_read_only_search(self):
        # Use the SDK client for the real initialization handshake. Closing stdin
        # immediately after sending all messages can cancel in-flight requests.
        import anyio
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async def list_tools():
            params = StdioServerParameters(
                command=sys.executable,
                args=["-I", str(ROOT / "mcp" / "server.py"), "--config", str(ROOT / "config.example.json")],
                cwd=ROOT,
            )
            with anyio.fail_after(30):
                async with stdio_client(params) as (read_stream, write_stream):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        return await session.list_tools()

        result = asyncio.run(list_tools())
        search = next(t for t in result.tools if t.name == "search_docs")
        self.assertTrue(search.annotations.read_only_hint)
        self.assertIn("query", search.input_schema["properties"])



if __name__ == "__main__":
    unittest.main()
