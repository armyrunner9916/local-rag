"""Check candidate diagnostics show expected passages before and after filtering."""
import unittest
from unittest.mock import patch

import diagnose_retrieval as diagnostic
import rag_search as R


class DiagnosticTests(unittest.TestCase):
    def test_reports_rejected_candidate_and_marker(self):
        cfg = {"collections": {"sample": {}}, "search": {"weak_min_evidence": 2}}
        hit = {"id": "h", "file_name": "handbook.md", "page": 0, "chunk_index": 0,
               "vector": [.3, .953939], "text": "Rain: rescheduled to the next open weekday."}
        with patch.object(R, "load_config", return_value=cfg), patch.object(R, "embed_query", return_value=[1., 0.]), \
             patch.object(R, "_hybrid", return_value=[hit]), patch.object(R, "rare_terms", return_value=["rain"]):
            result = diagnostic.diagnose("sample", "rain day", marker="next open weekday")
        self.assertEqual(result["candidates"][0]["candidate_rank"], 1)
        self.assertTrue(result["candidates"][0]["contains_marker"])
        self.assertFalse(result["candidates"][0]["passes_filters"])


if __name__ == "__main__":
    unittest.main()
