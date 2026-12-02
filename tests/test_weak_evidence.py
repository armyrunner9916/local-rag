"""Behavioral checks for the optional weak-result evidence rule and benchmark markers."""
import unittest
from collections import Counter
from unittest.mock import patch

import eval as evaluation
import calibrate_floor as calibration
import rag_search as R


class WeakEvidenceTests(unittest.TestCase):
    def test_unique_single_topic_can_pass_but_related_questions_cannot(self):
        counts = Counter({"timesheets": 1, "landscaping": 1, "services": 1, "price": 2})
        with patch.object(R, "rare_terms", return_value=[]), patch.object(R, "table_name", return_value="sample"), \
             patch.object(R, "active_table_name", return_value="sample-build"), \
             patch.dict(R._df, {("sample", "sample-build"): (counts, 7)}, clear=True):
            text = "Timesheets are due by noon every Friday."
            self.assertTrue(R.distinctive_singleton("sample", "When is the deadline for weekly timesheets?", text))
            self.assertFalse(R.distinctive_singleton("sample", "When are timesheets audited?", text))
            self.assertFalse(R.distinctive_singleton("sample", "What is the price of snow removal?", "Service price sheet"))
            self.assertFalse(R.distinctive_singleton("sample", "What is the company's refund policy for cancelled landscaping services?", "Landscaping work"))
            self.assertFalse(R.distinctive_singleton("sample", "What is the price?", "Service price sheet"))
            self.assertFalse(R.distinctive_singleton("sample", "When are timesheets due?", "No timesheet details."))
            counts["timesheets"] = 2
            self.assertFalse(R.distinctive_singleton("sample", "When are timesheets due?", text))

    def test_unique_fallback_needs_main_floor(self):
        self.assertTrue(R.passes_floor(.558, True, .52, .40, weak_min_evidence=2, distinctive=True))
        self.assertFalse(R.passes_floor(.50, True, .52, .40, weak_min_evidence=2, distinctive=True))

    def test_context_words_or_dates_alone_do_not_satisfy_weak_rule(self):
        cases = [
            ("What is the price of snow removal?", "Service price sheet: weekly mowing $55."),
            ("What did the team decide about snow removal on 2025-04-14?", "Crew meeting 2025-04-14: The team agreed to buy a mower."),
            ("How much is employee vision insurance?", "Employee handbook and workplace rules."),
        ]
        for question, passage in cases:
            with self.subTest(question=question):
                self.assertLess(len(R.evidence_terms(question, passage)), 2)
                self.assertFalse(R.passes_floor(.55, True, .52, .4, evidence_count=len(R.evidence_terms(question, passage)), weak_min_evidence=2))

    def test_specific_words_can_preserve_a_weak_result(self):
        question = "What protective gear does a string trimmer operator need?"
        passage = "Safety gear: string trimmer operators need a face shield."
        self.assertTrue(R.passes_floor(.447, True, .52, .4, evidence_count=len(R.evidence_terms(question, passage)), weak_min_evidence=2))

    def test_search_applies_rule_and_diagnostic_override_bypasses_it(self):
        cfg = {"collections": {"sample": {}}, "search": {"weak_min_evidence": 2}}
        hit = {"id": "prices", "file_name": "prices.md", "source_path": "prices.md", "date": "2025-01-01",
               "date_source": "override", "page": 0, "vector": [.55, .83516465],
               "text": "Service price sheet: weekly mowing $55.", "status": "final", "audience": "general", "doc_kind": "pricing"}
        with patch.object(R, "load_config", return_value=cfg), patch.object(R, "_live_route", return_value=None), \
             patch.object(R, "embed_query", return_value=[1., 0.]), patch.object(R, "rare_terms", return_value=["price"]), \
             patch.object(R, "_hybrid", return_value=[hit]):
            self.assertEqual(R._search("What is the price of snow removal?", collection="sample")["route"], "not_found")
            self.assertEqual(R._search("What is the price of snow removal?", collection="sample", floor=-1)["route"], "documents")

    def test_rule_is_optional_and_does_not_block_strong_results(self):
        self.assertTrue(R.passes_floor(.55, True, .52, .4, weak_min_evidence=0))
        self.assertTrue(R.passes_floor(.65, False, .52, .4, weak_min_evidence=2))
        self.assertFalse(R.passes_floor(.39, True, .52, .4, evidence_count=3, weak_min_evidence=2))

    def test_experimental_all_candidate_evidence_can_filter_strong_match(self):
        self.assertTrue(R.passes_floor(.75, True, .52, .4, evidence_count=0))
        self.assertFalse(R.passes_floor(.75, True, .52, .4, evidence_count=0, all_min_evidence=2))
        self.assertTrue(R.passes_floor(.75, True, .52, .4, evidence_count=2, all_min_evidence=2))
        self.assertFalse(R.passes_floor(.55, True, .52, .4, evidence_count=1, weak_min_evidence=2,
                                        distinctive=True, all_min_evidence=2))

    def test_expected_marker_must_match_correct_file_and_passage(self):
        hits = [{"file": "right.md", "text": "Unrelated text"},
                {"file": "wrong.md", "text": "the right answer"},
                {"file": "right.md", "text": "The right\n answer is here"}]
        self.assertEqual(evaluation.passage_rank(hits, ["right.md"], "right answer"), 3)

    def test_evaluator_reports_source_and_passage_separately(self):
        result = {"route": "documents", "results": [{"file": "right.md", "text": "unrelated"}]}
        with patch.object(evaluation.R, "search_docs", return_value=result):
            summary, _, _ = evaluation.evaluate("sample", [{"q": "q", "expected": ["right.md"], "expected_text": "answer"}], [])
        self.assertEqual(summary["hit1"], 1)
        self.assertEqual(summary["passage_hit1"], 0)
        self.assertEqual(summary["passage_questions"], 1)

    def test_calibration_marks_only_the_matching_source_and_text_as_expected(self):
        result = {"route": "documents", "results": [
            {"file": "wrong.md", "text": "the answer", "score": .8},
            {"file": "right.md", "text": "unrelated", "score": .7},
            {"file": "right.md", "text": "the answer", "score": .5}]}
        with patch.object(R, "search_docs", return_value=result), patch.object(R, "rare_terms", return_value=[]):
            features = calibration.features("sample", "the answer", expected=["right.md"], expected_text="answer")
        self.assertEqual([x["expected"] for x in features], [False, False, True])


if __name__ == "__main__":
    unittest.main()
