"""Reproducible CUAD answer-span extraction and spaCy preprocessing."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import spacy
from spacy.matcher import Matcher

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "CUADv1.json"
CLAUSES_OUTPUT = PROJECT_ROOT / "data" / "processed" / "clauses.csv"
PROCESSED_OUTPUT = PROJECT_ROOT / "data" / "processed" / "processed_clauses.csv"
VALIDATION_OUTPUT = PROJECT_ROOT / "data" / "processed" / "extraction_validation.json"

LEGAL_KEEP_WORDS = frozenset(
    {"not", "no", "without", "unless", "may", "shall", "must", "except", "cannot"}
)

LEGAL_PATTERNS: dict[str, list[list[dict[str, Any]]]] = {
    "termination": [[{"LOWER": "terminate"}], [{"LOWER": "termination"}]],
    "notice_period": [[{"LOWER": "prior"}, {"LOWER": "written"}, {"LOWER": "notice"}]],
    "governing_law": [[{"LOWER": "governing"}, {"LOWER": "law"}]],
    "confidentiality": [[{"LOWER": "confidential"}, {"LOWER": "information"}]],
    "indemnification": [[{"LOWER": "indemnify"}], [{"LOWER": "indemnification"}]],
    "liability_cap": [[{"LOWER": "limitation"}, {"LOWER": "of"}, {"LOWER": "liability"}]],
}


def extract_records(json_path: Path | str = DEFAULT_INPUT) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract valid annotated spans and account for every rejected answer."""
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as handle:
        dataset = json.load(handle)
    if not isinstance(dataset, dict) or not isinstance(dataset.get("data"), list):
        raise ValueError("CUAD JSON must contain a top-level 'data' list.")

    records: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    answers_seen = 0
    for contract in dataset["data"]:
        contract_name = contract.get("title") if isinstance(contract, dict) else None
        for paragraph in contract.get("paragraphs", []) if isinstance(contract, dict) else []:
            context = paragraph.get("context") if isinstance(paragraph, dict) else None
            for qa in paragraph.get("qas", []) if isinstance(paragraph, dict) else []:
                question = qa.get("question", "") if isinstance(qa, dict) else ""
                match = re.search(r'related to "([^"]+)"', question)
                category = match.group(1) if match else None
                answers = qa.get("answers", []) if isinstance(qa, dict) else []
                for answer in answers if isinstance(answers, list) else []:
                    answers_seen += 1
                    text = answer.get("text") if isinstance(answer, dict) else None
                    start = answer.get("answer_start") if isinstance(answer, dict) else None
                    reason = None
                    if not isinstance(contract_name, str) or not contract_name.strip():
                        reason = "missing_contract_name"
                    elif not isinstance(category, str) or not category.strip():
                        reason = "unparseable_category_question"
                    elif not isinstance(context, str):
                        reason = "missing_context"
                    elif not isinstance(text, str) or not text.strip():
                        reason = "empty_or_invalid_answer_text"
                    elif isinstance(start, bool) or not isinstance(start, int):
                        reason = "invalid_answer_start_type"
                    elif start < 0 or start + len(text) > len(context):
                        reason = "answer_span_out_of_bounds"
                    elif context[start : start + len(text)] != text:
                        reason = "answer_text_does_not_match_source_span"
                    if reason:
                        rejected[reason] += 1
                        continue
                    records.append(
                        {
                            "contract": contract_name,
                            "category": category,
                            "clause": text,
                            "start_position": start,
                        }
                    )
    columns = ["contract", "category", "clause", "start_position"]
    frame = pd.DataFrame.from_records(records, columns=columns)
    report = {
        "source": str(path),
        "answers_seen": answers_seen,
        "valid_records": len(frame),
        "rejected_records": sum(rejected.values()),
        "rejection_reasons": dict(sorted(rejected.items())),
    }
    return frame, report


def build_matcher(nlp: Any) -> Matcher:
    matcher = Matcher(nlp.vocab)
    for name, patterns in LEGAL_PATTERNS.items():
        matcher.add(name.upper(), patterns)
    return matcher


def normalize_text(text: str) -> str:
    """Normalize Unicode compatibility forms and whitespace, retaining wording."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def extract_pdf_pages(pdf_source: Any) -> list[dict[str, Any]]:
    """Extract selectable text from each PDF page without merging page context."""
    from PyPDF2 import PdfReader

    reader = PdfReader(pdf_source)
    return [
        {"page_number": index + 1, "text": page.extract_text() or ""}
        for index, page in enumerate(reader.pages)
    ]


_CLAUSE_HEADING = re.compile(
    r"(?im)^[ \t]*(?="
    r"(?:(?:ARTICLE|SECTION|CLAUSE)\s+(?:\d+(?:\.\d+)*|[IVXLCDM]+|[٠-٩]+)\b"
    r"|(?:المادة|القسم|البند|الفصل)\s+(?:[\d٠-٩]+(?:\.[\d٠-٩]+)*|[IVXLCDM]+)"
    r"|(?:\d+(?:\.\d+)*|[٠-٩]+(?:\.[٠-٩]+)*|[IVXLCDM]+)[.)]?\s+(?=[A-Z\u0600-\u06ff]))"
    r")"
)


def split_contract_into_clauses(text: str) -> list[str]:
    """Split a contract at common English/Arabic headings, then use paragraphs as fallback."""
    if not isinstance(text, str) or not text.strip():
        return []

    positions = [match.start() for match in _CLAUSE_HEADING.finditer(text)]
    if positions:
        parts: list[str] = []
        if positions[0] > 0:
            preamble = text[: positions[0]].strip()
            if preamble:
                parts.append(preamble)
        for index, start in enumerate(positions):
            end = positions[index + 1] if index + 1 < len(positions) else len(text)
            clause = text[start:end].strip()
            if clause:
                parts.append(clause)
        return parts

    # Text extraction often loses the visual heading styles. Blank-line paragraph
    # grouping gives users reviewable candidates without dropping any source text.
    return [part.strip() for part in re.split(r"\n\s*\n+", text) if part.strip()]



def preprocess_clause(text: str, nlp: Any, matcher: Matcher | None = None) -> dict[str, Any]:
    normalized = normalize_text(text)
    doc = nlp(normalized)

    keep = []
    pos_tags = []
    token_pos = []
    stopword_results = []
    lemmatization_results = []
    tokenization = [token.text for token in doc if not token.is_space]
    entities = [
        {"text": ent.text, "label": ent.label_}
        for ent in doc.ents
    ]

    for token in doc:
        if not token.is_space:
            token_pos.append({
                "text": token.text,
                "pos": token.pos_,
                "tag": token.tag_,
                "lemma": token.lemma_ or token.text,
            })

    i = 0

    while i < len(doc):
        token = doc[i]

        if token.is_space or token.is_punct:
            if token.is_punct:
                stopword_results.append({
                    "token": token.text,
                    "decision": "removed",
                    "reason": "punctuation",
                })
            i += 1
            continue

        lower = token.text.lower()

        # Preserve "cannot" as one legal term
        if (
            lower == "can"
            and i + 1 < len(doc)
            and doc[i + 1].text.lower() == "not"
        ):
            keep.append("cannot")
            stopword_results.extend([
                {"token": token.text, "decision": "preserved", "reason": "legal negation"},
                {"token": doc[i + 1].text, "decision": "preserved", "reason": "combined as cannot"},
            ])
            lemmatization_results.append({
                "source": "can not",
                "lemma": "cannot",
            })
            i += 2
            continue

        if token.is_stop and lower not in LEGAL_KEEP_WORDS:
            stopword_results.append({
                "token": token.text,
                "decision": "removed",
                "reason": "spaCy stopword",
            })
            i += 1
            continue

        lemma = (token.lemma_ or token.text).lower().strip()

        if lemma:
            keep.append(lemma)
            if lower in LEGAL_KEEP_WORDS and token.is_stop:
                reason = "preserved legal negation/modality"
            else:
                reason = "not a spaCy stopword"
            stopword_results.append({
                "token": token.text,
                "decision": "preserved",
                "reason": reason,
            })
            lemmatization_results.append({"source": token.text, "lemma": lemma})

        pos_tags.append({
            "text": token.text,
            "pos": token.pos_,
            "tag": token.tag_,
            "lemma": token.lemma_
        })

        i += 1

    matches = []

    if matcher is not None:
        for match_id, start, end in matcher(doc):
            matches.append({
                "pattern": nlp.vocab.strings[match_id],
                "text": doc[start:end].text,
                "start": start,
                "end": end
            })

    return {
        "normalized_text": normalized,
        "processed_text": " ".join(keep),
        "tokenization": json.dumps(tokenization, ensure_ascii=False),
        "stopword_results": json.dumps(stopword_results, ensure_ascii=False),
        "lemmatization_results": json.dumps(lemmatization_results, ensure_ascii=False),
        "token_pos": json.dumps(token_pos, ensure_ascii=False),
        "pos_tags": json.dumps(pos_tags, ensure_ascii=False),
        "entities": json.dumps(entities, ensure_ascii=False),
        "matcher_matches": json.dumps(matches, ensure_ascii=False)
    }



def process_frame(frame: pd.DataFrame, nlp: Any) -> pd.DataFrame:
    matcher = build_matcher(nlp)
    values = [preprocess_clause(str(text), nlp, matcher) for text in frame["clause"]]
    return pd.concat([frame.reset_index(drop=True), pd.DataFrame(values)], axis=1)


def run_pipeline(
    input_path: Path | str = DEFAULT_INPUT,
    clauses_path: Path | str = CLAUSES_OUTPUT,
    processed_path: Path | str = PROCESSED_OUTPUT,
    validation_path: Path | str = VALIDATION_OUTPUT,
    model: str = "en_core_web_sm",
) -> dict[str, Any]:
    clauses, report = extract_records(input_path)
    nlp = spacy.load(model)
    processed = process_frame(clauses, nlp)
    for out in (Path(clauses_path), Path(processed_path), Path(validation_path)):
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    clauses.to_csv(clauses_path, index=False, encoding="utf-8")
    processed.to_csv(processed_path, index=False, encoding="utf-8")
    Path(validation_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_pipeline(), indent=2))
