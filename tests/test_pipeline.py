import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import spacy

from legal_contract_risk_analyzer.pipeline import (
    LEGAL_KEEP_WORDS,
    build_matcher,
    extract_pdf_pages,
    extract_records,
    preprocess_clause,
    split_contract_into_clauses,
)


class ExtractionTests(unittest.TestCase):
    def test_extracts_pdf_text_separately_by_page(self):
        class Page:
            def __init__(self, text):
                self.text = text

            def extract_text(self):
                return self.text

        class Reader:
            pages = [Page("Page one."), Page(None), Page("Page three.")]

        with patch("PyPDF2.PdfReader", return_value=Reader()):
            pages = extract_pdf_pages(BytesIO(b"fake pdf"))
        self.assertEqual(pages, [
            {"page_number": 1, "text": "Page one."},
            {"page_number": 2, "text": ""},
            {"page_number": 3, "text": "Page three."},
        ])

    def test_splits_english_and_arabic_clause_headings(self):
        text = (
            "Preamble\n\n"
            "SECTION 1. Payment\nThe buyer shall pay.\n\n"
            "المادة ٢: الإنهاء\nيجوز لأي طرف الإنهاء."
        )
        clauses = split_contract_into_clauses(text)
        self.assertEqual(len(clauses), 3)
        self.assertTrue(clauses[1].startswith("SECTION 1."))
        self.assertTrue(clauses[2].startswith("المادة ٢"))

    def test_uses_paragraphs_when_no_headings_are_detected(self):
        text = "First paragraph.\n\nSecond paragraph."
        self.assertEqual(
            split_contract_into_clauses(text),
            ["First paragraph.", "Second paragraph."],
        )

    def test_empty_contract_has_no_clauses(self):
        self.assertEqual(split_contract_into_clauses(" \n "), [])

    def test_extracts_valid_span_and_reports_invalid_answer(self):
        fixture = {
            "version": "test",
            "data": [{"title": "Sample Contract", "paragraphs": [{
                "context": "The parties shall agree.",
                "qas": [{"question": 'related to "Parties"', "answers": [
                    {"text": "parties", "answer_start": 4},
                    {"text": "missing", "answer_start": 99},
                    {"text": "  ", "answer_start": 0},
                ]}],
            }]}],
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.json"
            path.write_text(json.dumps(fixture), encoding="utf-8")
            frame, report = extract_records(path)
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.iloc[0].to_dict(), {
            "contract": "Sample Contract", "category": "Parties", "clause": "parties", "start_position": 4
        })
        self.assertEqual(report["answers_seen"], 3)
        self.assertEqual(report["valid_records"], 1)
        self.assertEqual(report["rejection_reasons"]["answer_span_out_of_bounds"], 1)
        self.assertEqual(report["rejection_reasons"]["empty_or_invalid_answer_text"], 1)


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.nlp = spacy.blank("en")
        self.nlp.add_pipe("sentencizer")

    def test_normalization_punctuation_and_matcher(self):
        matcher = build_matcher(self.nlp)
        result = preprocess_clause("  Governing   law, and termination. ", self.nlp, matcher)
        self.assertEqual(result["normalized_text"], "Governing law, and termination.")
        self.assertIn("governing law", [m["text"].lower() for m in json.loads(result["matcher_matches"])])
        self.assertNotIn(",", result["processed_text"])

    def test_legal_negation_and_modals_are_preserved(self):
        text = "not no without unless may shall must except cannot"
        result = preprocess_clause(text, self.nlp)
        for word in LEGAL_KEEP_WORDS:
            self.assertIn(word, result["processed_text"].split())

    def test_pos_and_entity_fields_are_serialized(self):
        result = preprocess_clause("Acme shall pay.", self.nlp)
        self.assertEqual(json.loads(result["pos_tags"])[1]["text"], "shall")
        self.assertEqual(json.loads(result["entities"]), [])

    def test_explainability_fields_share_the_model_preprocessing_result(self):
        result = preprocess_clause(
            "The parties shall not terminate the agreement.",
            self.nlp,
            build_matcher(self.nlp),
        )
        tokens = json.loads(result["tokenization"])
        decisions = json.loads(result["stopword_results"])
        lemmas = json.loads(result["lemmatization_results"])
        token_pos = json.loads(result["token_pos"])

        self.assertIn("The", tokens)
        self.assertTrue(any(item["token"] == "The" and item["decision"] == "removed" for item in decisions))
        self.assertTrue(any(item["token"] == "not" and item["decision"] == "preserved" for item in decisions))
        self.assertTrue(any(item["source"] == "terminate" for item in lemmas))
        self.assertEqual(len(token_pos), len(tokens))
        self.assertIn("not", result["processed_text"].split())


if __name__ == "__main__":
    unittest.main()
