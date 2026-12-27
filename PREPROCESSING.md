# CUAD extraction and preprocessing

Run from the repository root after installing `requirements.txt` and the spaCy English model:

```powershell
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
$env:PYTHONPATH = "src"
python -m legal_contract_risk_analyzer.pipeline
```

The pipeline reads `data/raw/CUADv1.json` and writes `data/processed/clauses.csv`,
`data/processed/processed_clauses.csv`, and `data/processed/extraction_validation.json`.
It refuses to overwrite any of these output files. Remove or move prior generated outputs
deliberately before rerunning.

## Extraction and validation

Each CUAD answer becomes one row with the original contract title, category label,
answer text, and character start offset. Rows with a missing contract/category/context,
empty answer, invalid offset type, out-of-bounds span, or answer text that does not match
the source context at its offset are skipped. The JSON report records the number of
answers examined and the count for each rejection reason. CUAD's original category
labels are retained; no risk labels are created.

## Preprocessing decisions

`clause` remains unchanged. `normalized_text` applies Unicode NFKC normalization and
collapses whitespace. `processed_text` is tokenized by spaCy, drops punctuation and
ordinary stopwords, lowercases lemmas, and explicitly keeps `not`, `no`, `without`,
`unless`, `may`, `shall`, `must`, `except`, and `cannot`. POS token details, NER entities,
and selected expression matches are stored as JSON strings in separate CSV columns.
Matcher patterns flag selected expressions such as governing law, termination,
confidential information, indemnification, notice, and limitation of liability; these
are indicators for later review, not legal conclusions or risk labels.

## Limitations

The spaCy small English model is a general-purpose model, not a CUAD-trained legal NER
system. Its entity labels and lemmas may be imperfect on contracts. Matcher patterns
are intentionally limited examples and will miss varied drafting. Clause boundaries
are CUAD's annotated answer spans and can overlap or be short fragments; they are not
reconstructed full clauses. Preprocessed text is for model input and must not replace
the source text in review.

## Uploaded contract review

The Streamlit app extracts selectable PDF text page by page and splits it at common
English and Arabic article, section, clause, and numbered headings. When headings
cannot be identified, blank-line-separated paragraphs are offered as reviewable
candidates. These are candidate boundaries: users should review and edit the clauses
before running analysis. Scanned PDFs need OCR, which is not configured.

For each clause, the app keeps the original text for legal review and Gemini risk
analysis. The saved TF-IDF V2 model receives the output of `preprocess_clause`. For
Arabic clauses, Gemini translates the clause to English only for the English-trained
V2 classification path; the original Arabic remains the source for risk analysis.
Classification results and Gemini risk indicators are shown as separate outputs.

The collapsed NLP preprocessing details use the same spaCy `Doc` and
`preprocess_clause` call that creates `processed_text`. They expose tokenization,
stopword decisions, lemmatization, POS tags for each token, entities, matcher hits,
and the exact final model input. Existing CSV preprocessing columns remain available;
the extra inspection fields are additive.

Set `GEMINI_API_KEY` in the process environment or a local `.env` file for translation
and Gemini risk analysis. The application never displays the key. The V2 classifier
can still classify English clauses when Gemini is not configured; Arabic
classification requires Gemini translation. Do not commit `.env` files.
