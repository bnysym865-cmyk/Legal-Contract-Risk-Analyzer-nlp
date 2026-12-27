from __future__ import annotations

import json
from io import BytesIO

from pypdf import PdfReader

from legal_contract_risk_analyzer.pdf_report import build_pdf_report


def _row(language: str, original_clause: str, explanation: str) -> dict:
    preprocessing = {
        "tokenization": json.dumps(["This", "Agreement", "shall", "not", "be", "assigned"]),
        "stopword_results": json.dumps([
            {"token": "shall", "decision": "preserved", "reason": "preserved legal negation/modality"},
            {"token": "be", "decision": "removed", "reason": "spaCy stopword"},
        ]),
        "lemmatization_results": json.dumps([
            {"source": "assigned", "lemma": "assign"},
        ]),
        "token_pos": json.dumps([
            {"text": "Agreement", "pos": "NOUN", "tag": "NN", "lemma": "agreement"},
        ]),
        "entities": json.dumps([{"text": "Acme Corp.", "label": "ORG"}]),
        "matcher_matches": json.dumps([
            {"pattern": "TERMINATION", "text": "termination", "start": 4, "end": 5},
        ]),
        "processed_text": "agreement shall not assign",
    }
    return {
        "clause_number": 1,
        "original_clause": original_clause,
        "language": language,
        "classification": {
            "predicted_category": "Governing Law",
            "top_predictions": [
                {"category": "Governing Law", "score": 0.82},
                {"category": "Agreement Date", "score": 0.11},
                {"category": "Audit Rights", "score": 0.07},
            ],
            "model_input_text": "This Agreement shall not be assigned",
            "classification_translation_used": language == "Arabic",
            "preprocessing": preprocessing,
        },
        "gemini_risk_analysis": {
            "risk_level": "MEDIUM",
            "risk_indicators": ["Possible ambiguity" if language == "English" else "احتمال وجود غموض"],
            "explanation": explanation,
            "recommendations": ["Define the governing law" if language == "English" else "حدد القانون الحاكم"],
            "missing_context": ["The contract does not identify a forum" if language == "English" else "لا يحدد العقد جهة الاختصاص"],
        },
    }


def _extract_text(pdf: bytes) -> str:
    reader = PdfReader(BytesIO(pdf))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def test_english_pdf_contains_report_and_original_clause() -> None:
    clause = "This Agreement shall be governed by the laws of New York."
    pdf = build_pdf_report([_row("English", clause, "The governing law is stated.")], "English", "sample.pdf")

    assert pdf.startswith(b"%PDF-")
    text = _extract_text(pdf)
    assert "Legal Contract Risk Analysis Report" in text
    assert "Top 3 model scores" in text
    assert "NLP preprocessing details" in text
    assert "This Agreement shall be governed by the laws of New York." in text
    assert "The governing law is stated." in text
    assert "contract_clause_report" not in text


def test_arabic_pdf_contains_arabic_labels_and_preserves_original_clause() -> None:
    clause = "تخضع هذه الاتفاقية لقوانين المملكة العربية السعودية."
    explanation = "ينبغي توضيح القانون الحاكم ومراجعة نطاق تطبيقه."
    pdf = build_pdf_report([_row("Arabic", clause, explanation)], "Arabic", "اتفاقية.pdf")

    assert pdf.startswith(b"%PDF-")
    text = _extract_text(pdf)
    assert "تقرير تحليل مخاطر العقد" in text
    assert "الملخص التنفيذي" in text
    assert "التفسير" in text
    assert clause in text
    assert explanation in text
    assert "Governing Law" in text
