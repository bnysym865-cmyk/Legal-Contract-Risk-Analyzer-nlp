"""Streamlit interface for clause-level contract review."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import spacy
import streamlit as st

try:
    from dotenv import load_dotenv
except ImportError:  # The app can still run with environment variables set directly.
    load_dotenv = None

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None
    genai_types = None

if load_dotenv is not None:
    load_dotenv()

st.set_page_config(
    page_title="Legal Contract Risk Analyzer",
    page_icon="⚖️",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from legal_contract_risk_analyzer.pipeline import (  # noqa: E402
    build_matcher,
    extract_pdf_pages,
    preprocess_clause,
    split_contract_into_clauses,
)
from legal_contract_risk_analyzer.gemini_retry import (  # noqa: E402
    GEMINI_REQUEST_GATE,
    analyze_pending_gemini_clauses,
)
from legal_contract_risk_analyzer.pdf_report import (  # noqa: E402
    REPORT_LABELS,
    build_pdf_report,
)

MODEL_PATH = PROJECT_ROOT / "models" / "saved" / "tfidf_v2_logistic_regression.joblib"
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_API_KEY = st.secrets.get(
    "GEMINI_API_KEY",
    os.getenv("GEMINI_API_KEY")
)
gemini_client = (
    genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=genai_types.HttpOptions(
            retry_options=genai_types.HttpRetryOptions(attempts=1)
        ),
    )
    if genai and genai_types and GEMINI_API_KEY
    else None
)


@st.cache_resource
def load_model() -> dict[str, Any]:
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_nlp() -> tuple[Any, Any]:
    pipeline = spacy.load("en_core_web_sm")
    return pipeline, build_matcher(pipeline)


try:
    saved_model = load_model()
    model = saved_model["model"]
    vectorizer = saved_model["vectorizer"]
    nlp, matcher = load_nlp()
except Exception as error:
    st.error(f"Could not load the saved model or spaCy pipeline: {error}")
    st.stop()


def gemini_text(prompt: str) -> str:
    if gemini_client is None:
        raise RuntimeError(
            "Gemini is unavailable. Configure GEMINI_API_KEY and install google-genai."
        )
    response = GEMINI_REQUEST_GATE.run(
        lambda: gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
    )
    if not response.text:
        raise ValueError("Gemini returned an empty response.")
    return response.text.strip()


def translate_for_classification(text: str) -> str:
    prompt = f"""Translate this Arabic legal contract clause into English.
Preserve its exact legal meaning and terminology. Do not summarize or add information.
Return only the English translation.

Clause:
{text}
"""
    return gemini_text(prompt)


def classify_clause(text: str, language: str) -> dict[str, Any]:
    """Use only the saved V2 model for category classification."""
    model_input = translate_for_classification(text) if language == "Arabic" else text
    preprocessing = preprocess_clause(model_input, nlp, matcher)
    processed_text = preprocessing["processed_text"]
    if not processed_text.strip():
        raise ValueError("No usable text remained after the existing preprocessing steps.")

    transformed = vectorizer.transform([processed_text])
    predicted = str(model.predict(transformed)[0])
    probabilities = model.predict_proba(transformed)[0]
    ranked_indices = probabilities.argsort()[::-1][:3]
    return {
        "predicted_category": predicted,
        "top_predictions": [
            {
                "category": str(model.classes_[index]),
                "score": float(probabilities[index]),
            }
            for index in ranked_indices
        ],
        "model_input_text": model_input,
        "classification_translation_used": language == "Arabic",
        "preprocessing": preprocessing,
    }


def analyze_risk(text: str, language: str) -> dict[str, Any]:
    """Ask Gemini for preliminary indicators using the original clause text."""
    response_text = gemini_text(f"""Analyze this legal contract clause carefully.
Clause language: {language}

Original clause:
{text}

Return ONLY a valid JSON object with these keys:
{{
  "risk_level": "HIGH, MEDIUM, or LOW",
  "risk_indicators": ["indicator"],
  "explanation": "Detailed explanation",
  "recommendations": ["recommendation"],
  "missing_context": ["missing information"]
}}

Rules:
- Respond in {language}.
- HIGH means potentially significant concerns; MEDIUM means unclear terms or missing context.
- LOW means no obvious concern was detected.
- Never claim the clause is illegal. Do not invent contract terms.
- Be cautious and explain uncertainty. This is not a legal opinion.
""")
    cleaned = response_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```").strip()
        cleaned = cleaned.removesuffix("```").strip()
    result = json.loads(cleaned)
    if not isinstance(result, dict):
        raise ValueError("Gemini risk response was not a JSON object.")
    level = str(result.get("risk_level", "MEDIUM")).upper()
    result["risk_level"] = level if level in {"HIGH", "MEDIUM", "LOW"} else "MEDIUM"
    for field in ("risk_indicators", "recommendations", "missing_context"):
        value = result.get(field, [])
        result[field] = value if isinstance(value, list) else [str(value)]
    result["explanation"] = str(result.get("explanation", "No explanation provided."))
    return result


def clause_key(index: int, text: str, language: str) -> str:
    digest = hashlib.sha256(f"{language}\0{text}".encode("utf-8")).hexdigest()[:16]
    return f"{index}:{digest}"


def replace_review_clauses(
    clauses: list[str], analysis_language: str | None = None
) -> None:
    """Reset review widgets and stale results when a new contract is segmented."""
    st.session_state["review_revision"] = st.session_state.get("review_revision", 0) + 1
    for key in list(st.session_state):
        if key.startswith("review_clause_"):
            del st.session_state[key]
    st.session_state["contract_clauses"] = clauses
    st.session_state["classification_results"] = {}
    st.session_state["risk_results"] = {}
    if clauses:
        st.session_state["analysis_language"] = (
            analysis_language
            or st.session_state.get("contract_language", "English")
        )
    else:
        st.session_state.pop("analysis_language", None)


def show_preprocessing_details(original_text: str, result: dict[str, Any]) -> None:
    if result.get("classification_translation_used"):
        st.markdown("**Original clause (Arabic; preserved for review and Gemini):**")
        st.text(original_text)
        st.markdown("**English translation used only as the V2 classifier input:**")
        st.text(result["model_input_text"])
    else:
        st.markdown("**Original clause (also the V2 preprocessing input):**")
        st.text(original_text)

    preprocessing = result["preprocessing"]
    st.markdown("**1. Tokenization**")
    st.code(" | ".join(json.loads(preprocessing["tokenization"])), language=None)

    st.markdown("**2. Stopword removal and legal term preservation**")
    decisions = json.loads(preprocessing["stopword_results"])
    if decisions:
        st.dataframe(decisions, hide_index=True, width="stretch")
    else:
        st.caption("No non-space tokens were found.")

    st.markdown("**3. Lemmatization**")
    lemmas = json.loads(preprocessing["lemmatization_results"])
    if lemmas:
        st.dataframe(lemmas, hide_index=True, width="stretch")
    else:
        st.caption("No tokens were retained for lemmatization.")

    st.markdown("**4. POS tags for each token**")
    pos_rows = json.loads(preprocessing["token_pos"])
    if pos_rows:
        st.dataframe(pos_rows, hide_index=True, width="stretch")
    else:
        st.caption("No tokens were found.")

    st.markdown("**5. Named entities**")
    entities = json.loads(preprocessing["entities"])
    st.json(entities if entities else {"entities": []})

    st.markdown("**6. Legal Matcher pattern matches**")
    matches = json.loads(preprocessing["matcher_matches"])
    st.json(matches if matches else {"matches": []})

    st.markdown("**7. Final processed_text passed to TF-IDF V2**")
    st.code(preprocessing["processed_text"] or "(empty)", language=None)


st.title("⚖️ Legal Contract Risk Analyzer")
st.markdown("### Clause-by-clause preliminary contract review")
st.caption(
    "TF-IDF V2 classification and Gemini risk indicators are separate outputs. "
    "Automated results are preliminary and are not legal advice."
)

if st.session_state.get("analysis_language") in {"English", "Arabic"}:
    st.session_state["contract_language"] = st.session_state["analysis_language"]

language = st.selectbox(
    "Contract language",
    ["English", "Arabic"],
    key="contract_language",
    disabled=bool(st.session_state.get("analysis_language")),
)
language = st.session_state.get("analysis_language", language)

if "contract_clauses" not in st.session_state:
    st.session_state["contract_clauses"] = []
if "classification_results" not in st.session_state:
    st.session_state["classification_results"] = {}
if "risk_results" not in st.session_state:
    st.session_state["risk_results"] = {}

if st.session_state.get("analysis_language") and st.button(
    "Start a new contract analysis", key="start_new_contract_analysis"
):
    replace_review_clauses([])
    st.session_state.pop("contract_source", None)
    st.rerun()

st.subheader("1. Upload and extract a PDF")
uploaded_pdf = st.file_uploader("Choose a text-based contract PDF", type=["pdf"])
if uploaded_pdf is not None:
    pdf_bytes = uploaded_pdf.getvalue()
    upload_digest = hashlib.sha256(pdf_bytes).hexdigest()
    if st.session_state.get("uploaded_pdf_digest") != upload_digest:
        try:
            pages = extract_pdf_pages(BytesIO(pdf_bytes))
            extracted_text = "\n\n".join(
                page["text"] for page in pages if page["text"].strip()
            )
            st.session_state["uploaded_pdf_digest"] = upload_digest
            st.session_state["pdf_pages"] = pages
            st.session_state["pdf_text"] = extracted_text
            st.session_state["contract_source"] = uploaded_pdf.name
            replace_review_clauses([])
        except Exception as error:
            st.error(f"PDF extraction failed: {error}")

    extracted_text = st.session_state.get("pdf_text", "")
    if extracted_text:
        st.success(
            f"Extracted selectable text from "
            f"{sum(bool(page['text'].strip()) for page in st.session_state['pdf_pages'])} page(s)."
        )
        with st.expander("Preview extracted PDF text", expanded=False):
            st.text_area("Extracted text", extracted_text[:20000], height=250, disabled=True)
        if st.button("Split PDF into clauses", type="primary"):
            clauses = split_contract_into_clauses(extracted_text)
            replace_review_clauses(clauses, language)
            st.rerun()
    elif st.session_state.get("uploaded_pdf_digest") == upload_digest:
        st.warning("No selectable text was found. This may be a scanned PDF; OCR is not configured.")

with st.expander("Or paste contract text", expanded=False):
    pasted_text = st.text_area("Paste contract text", height=180, key="pasted_contract_text")
    if st.button("Split pasted text into clauses"):
        replace_review_clauses(split_contract_into_clauses(pasted_text), language)
        st.session_state["contract_source"] = "Pasted contract text"
        st.rerun()

clauses = st.session_state["contract_clauses"]
if clauses:
    st.subheader(f"2. Review extracted clauses ({len(clauses)})")
    reviewed_clauses: list[str] = []
    for index, clause in enumerate(clauses, start=1):
        with st.expander(f"Clause {index}", expanded=False):
            edited = st.text_area(
                f"Clause {index} original text (editable)",
                value=clause,
                height=150,
                key=f"review_clause_{st.session_state['review_revision']}_{index}",
            )
            reviewed_clauses.append(edited)
    st.session_state["contract_clauses"] = reviewed_clauses

    left, right = st.columns(2)
    with left:
        if st.button("Classify all clauses with TF-IDF V2", type="primary"):
            results = st.session_state["classification_results"]
            progress = st.progress(0.0)
            for index, text in enumerate(reviewed_clauses, start=1):
                key = clause_key(index, text, language)
                if not text.strip():
                    results[key] = {"error": "Clause is empty."}
                else:
                    try:
                        results[key] = classify_clause(text, language)
                    except Exception as error:
                        results[key] = {"error": str(error)}
                progress.progress(index / len(reviewed_clauses))
            st.session_state["classification_results"] = results
            st.success("Clause classification finished.")

    with right:
        if st.button("Analyze each original clause with Gemini"):
            if gemini_client is None:
                st.error("Gemini is unavailable. Set GEMINI_API_KEY and install google-genai.")
            else:
                results = st.session_state["risk_results"]
                progress = st.progress(0.0)
                keyed_clauses = [
                    (clause_key(index, text, language), text)
                    for index, text in enumerate(reviewed_clauses, start=1)
                ]
                preserved_results = analyze_pending_gemini_clauses(
                    keyed_clauses,
                    results,
                    lambda text: analyze_risk(text, language),
                    on_progress=progress.progress,
                )
                st.success("Gemini risk analysis finished.")
                if preserved_results:
                    st.caption(
                        f"Preserved {preserved_results} successful clause result(s); "
                        "only pending or failed clauses were analyzed."
                    )

    report_rows = []
    st.subheader("3. Clause-by-clause report")
    for index, text in enumerate(reviewed_clauses, start=1):
        key = clause_key(index, text, language)
        classification = st.session_state["classification_results"].get(key)
        risk = st.session_state["risk_results"].get(key)
        with st.expander(f"Report for clause {index}", expanded=False):
            st.markdown("**Original clause text**")
            st.write(text)
            if classification:
                if "error" in classification:
                    st.error(f"Classification failed: {classification['error']}")
                else:
                    st.markdown(f"**Predicted category:** {classification['predicted_category']}")
                    st.markdown("**Top category scores**")
                    for item in classification["top_predictions"]:
                        st.write(f"{item['category']}: {item['score'] * 100:.2f}%")
                    with st.expander("NLP preprocessing details", expanded=False):
                        show_preprocessing_details(text, classification)
            else:
                st.caption("Classification has not been run for this clause yet.")

            st.markdown("**Gemini preliminary risk indicators**")
            if risk:
                if "error" in risk:
                    st.error(f"Risk analysis failed: {risk['error']}")
                else:
                    level = risk["risk_level"]
                    if level == "HIGH":
                        st.error("HIGH risk indicators")
                    elif level == "MEDIUM":
                        st.warning("MEDIUM risk indicators")
                    else:
                        st.success("LOW risk indicators")
                    st.markdown("**Indicators**")
                    st.write("\n".join(f"- {value}" for value in risk["risk_indicators"]) or "None returned.")
                    st.markdown("**Explanation**")
                    st.write(risk["explanation"])
                    st.markdown("**Recommendations**")
                    st.write("\n".join(f"- {value}" for value in risk["recommendations"]) or "None returned.")
                    st.markdown("**Missing context**")
                    st.write("\n".join(f"- {value}" for value in risk["missing_context"]) or "None returned.")
            else:
                st.caption("Gemini risk analysis has not been run for this clause yet.")

        report_rows.append({
            "clause_number": index,
            "original_clause": text,
            "language": language,
            "classification": classification,
            "gemini_risk_analysis": risk,
        })

    if report_rows:
        json_column, pdf_column = st.columns(2)
        with json_column:
            st.download_button(
                "Download clause report (JSON)",
                data=json.dumps(report_rows, ensure_ascii=False, indent=2),
                file_name="contract_clause_report.json",
                mime="application/json",
            )
        with pdf_column:
            try:
                pdf_bytes = build_pdf_report(
                    report_rows,
                    language=language,
                    contract_source=st.session_state.get("contract_source", ""),
                )
                st.download_button(
                    REPORT_LABELS[language]["download_pdf"],
                    data=pdf_bytes,
                    file_name=(
                        "contract_clause_report_en.pdf"
                        if language == "English"
                        else "contract_clause_report_ar.pdf"
                    ),
                    mime="application/pdf",
                )
            except Exception as error:
                st.error(f"PDF report generation failed: {error}")

st.divider()
st.caption(
    "TF-IDF V2 category scores are model outputs, not calibrated legal confidence. "
    "Gemini provides preliminary indicators only; a qualified lawyer should review the contract."
)
