"""Exercise publishing against a real local LanceDB without Ollama."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lancedb
from lancedb.table import LanceTable

import ingest
import rag_search as R
import refresh


class IndexPromotionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.previous_config, self.previous_db = R._CONFIG, R._db
        R._CONFIG = {"db_dir": self.tmp.name, "collections": {"sample": {"table": "sample"}}}
        R._db = None
        self.db = lancedb.connect(self.tmp.name)
        self.db.create_table("sample", data=[{"text": "test legacy", "vector": [1.0, 0.0]}])

    def tearDown(self):
        R._CONFIG, R._db = self.previous_config, self.previous_db
        self.tmp.cleanup()

    def build(self, text):
        return ingest.write_table("sample", [{"text": text}], [[1.0, 0.0]])

    def test_legacy_table_then_publish_and_refresh_resolve_new_table(self):
        self.assertEqual(R.active_table_name("sample"), "sample")
        self.assertEqual(self.build("test current"), 1)
        physical = R.active_table_name("sample")
        self.assertNotEqual(physical, "sample")
        self.assertEqual(R._table("sample").to_arrow().column("text").to_pylist(), ["test current"])
        self.assertEqual(refresh.table_rows("sample"), 1)
        self.assertEqual(self.db.open_table("sample").to_arrow().column("text").to_pylist(), ["test legacy"])

    def test_failed_pointer_promotion_preserves_prior_published_table(self):
        self.build("test known good")
        before = R.active_table_name("sample")
        with patch.object(ingest.os, "replace", side_effect=OSError("injected promotion failure")):
            with self.assertRaisesRegex(OSError, "injected"):
                self.build("test replacement")
        self.assertEqual(R.active_table_name("sample"), before)
        self.assertEqual(R._table("sample").to_arrow().column("text").to_pylist(), ["test known good"])
        self.assertEqual(list(Path(self.tmp.name).glob(".local-rag-pointer-*")), [])

    def test_invalid_pointer_fails_closed(self):
        R.table_pointer_path("sample").write_text(json.dumps({"logical": "other", "active": "sample__build_x"}))
        with self.assertRaisesRegex(ValueError, "invalid active table pointer"):
            R.active_table_name("sample")

    def test_failed_index_creation_preserves_prior_published_table(self):
        self.build("test known good")
        before = R.active_table_name("sample")
        with patch.object(LanceTable, "create_index", side_effect=RuntimeError("injected index failure")):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                self.build("test replacement")
        self.assertEqual(R.active_table_name("sample"), before)
        self.assertEqual(R._table("sample").to_arrow().column("text").to_pylist(), ["test known good"])


if __name__ == "__main__":
    unittest.main()
