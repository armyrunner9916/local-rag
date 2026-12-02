"""Regression tests for date boosting and off-topic evaluation; no model or database required."""
import unittest
from unittest.mock import patch

import eval as evaluation
import rag_search


def hit(name, vector, date="2025-04-14"):
    return {"id": name, "file_name": name, "source_path": name, "date": date,
            "date_source": "file name", "page": 0, "vector": vector,
            "text": "A passage about the crew meeting", "status": "final",
            "audience": "general", "doc_kind": "meeting"}


class DateRelevanceTests(unittest.TestCase):
    def search(self, normal, dated):
        cfg = {"collections": {"sample": {}}, "default_collection": "sample"}
        with patch.object(rag_search, "load_config", return_value=cfg), \
             patch.object(rag_search, "_live_route", return_value=None), \
             patch.object(rag_search, "embed_query", return_value=[1.0, 0.0]), \
             patch.object(rag_search, "rare_terms", return_value=[]), \
             patch.object(rag_search, "_hybrid", side_effect=[normal, dated]):
            return rag_search._search("What happened on 2025-04-14?", collection="sample")

    def test_matching_date_does_not_make_irrelevant_passage_pass(self):
        irrelevant = hit("wrong.md", [0.0, 1.0])
        result = self.search([irrelevant], [irrelevant])
        self.assertEqual(result["route"], "not_found")
        self.assertEqual(result["results"], [])

    def test_relevant_matching_date_is_prioritized_without_duplicates(self):
        dated = hit("dated.md", [0.8, 0.6])
        other = hit("other.md", [1.0, 0.0], "2025-04-15")
        result = self.search([other, dated], [dated])
        self.assertEqual(result["route"], "documents")
        self.assertEqual([r["file"] for r in result["results"]], ["dated.md", "other.md"])
        self.assertEqual(result["results"][0]["date_source"], "file name")


class OffTopicEvaluationTests(unittest.TestCase):
    def test_live_file_response_is_a_failure_to_abstain(self):
        responses = [
            {"route": "not_found", "results": []},
            {"route": "documents", "results": [{"file": "indexed.md"}]},
            {"route": "live_files", "results": [{"file": "live.md"}]},
        ]
        with patch.object(evaluation.R, "search_docs", side_effect=responses):
            summary, _, rows = evaluation.evaluate("sample", [], ["absent", "index", "live"])
        self.assertEqual(summary["off_topic_leaked"], 2)
        self.assertEqual([item["route"] for item in summary["leaks"]], ["documents", "live_files"])
        self.assertEqual([item["route"] for item in rows], ["not_found", "documents", "live_files"])


if __name__ == "__main__":
    unittest.main()
