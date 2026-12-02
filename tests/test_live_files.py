import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rag_search as R


class LiveFilesPolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "docs"
        self.root.mkdir()
        self.cfg = {
            "sensitive_terms": ["salary"],
            "exclude": {},
            "collections": {
                "one": {
                    "sources": [{"path": str(self.root), "recursive": False, "extensions": [".md"]}],
                    "labels": {"internal": {"name_patterns": ["internal"]},
                               "superseded": {"name_patterns": ["old"]}},
                    "live_files": {"question_pattern": "price", "files": []},
                },
                "two": {"sources": []},
            },
        }
        self.patcher = patch.object(R, "_CONFIG", self.cfg)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def file(self, name, text="Useful price information."):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        self.cfg["collections"]["one"]["live_files"]["files"].append(str(p))
        return p

    def search(self, collection="one", **kwargs):
        return R._live_route("what is the price?", collection, **kwargs)

    def test_filters_and_redacts_before_return(self):
        self.file("public.md", "Public price is five. Salary is secret.")
        self.file("internal.md", "Internal price is six.")
        self.file("old.md", "Old price is three.")
        result = self.search()
        self.assertEqual([r["file"] for r in result["results"]], ["public.md"])
        self.assertNotIn("Salary", result["results"][0]["text"])
        self.assertEqual(result["results"][0]["audience"], "general")
        result = self.search(include_internal=True, include_superseded=True)
        self.assertEqual([r["file"] for r in result["results"]], ["public.md", "internal.md", "old.md"])
        self.assertEqual(result["results"][1]["audience"], "internal")
        self.assertEqual(result["results"][2]["status"], "superseded")

    def test_skip_file_never_falls_back(self):
        self.file("public.md", "Price is five. Salary is secret.")
        self.cfg["collections"]["one"]["sensitive_mode"] = "skip_file"
        self.assertEqual(self.search()["route"], "not_found")

    def test_blocked_and_outside_source_fail_closed(self):
        self.file("passwords.md")
        with self.assertRaises(ValueError):
            self.search()
        self.cfg["collections"]["one"]["live_files"]["files"] = [str(Path(self.tmp.name) / "outside.md")]
        with self.assertRaises(ValueError):
            self.search()

    def test_symlink_outside_source_is_refused(self):
        outside = Path(self.tmp.name) / "outside.md"
        outside.write_text("secret")
        link = self.root / "link.md"
        link.symlink_to(outside)
        self.cfg["collections"]["one"]["live_files"]["files"] = [str(link)]
        with self.assertRaises(ValueError):
            self.search()

    def test_live_configuration_is_collection_scoped(self):
        self.file("public.md")
        self.assertIsNone(self.search(collection="two"))

    def test_active_legacy_global_configuration_fails_closed(self):
        self.cfg["live_files"] = {"question_pattern": "price", "files": ["secret.md"]}
        with self.assertRaisesRegex(ValueError, "global live_files"):
            self.search()

    def test_missing_live_file_is_an_error(self):
        p = self.file("missing.md")
        p.unlink()
        with patch.object(R, "log_error"):
            with self.assertRaises(RuntimeError):
                self.search()


if __name__ == "__main__":
    unittest.main()
