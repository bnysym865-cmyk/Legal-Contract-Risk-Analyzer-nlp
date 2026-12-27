"""Bilingual PDF reports built only from existing clause analysis results."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPORT_LABELS: dict[str, dict[str, str]] = {
    "English": {
        "title": "Legal Contract Risk Analysis Report",
        "subtitle": "Clause-by-clause preliminary review",
        "contract_information": "Contract information",
        "source": "Source",
        "analysis_language": "Analysis language",
        "generated": "Generated",
        "analysis_summary": "Analysis summary",
        "clause_count": "Extracted clauses",
        "classification_count": "Classified clauses",
        "risk_count": "Risk analyses completed",
        "executive_summary": "Executive summary",
        "summary_text": "The report contains {clauses} clause(s). TF-IDF V2 classification is available for {classified} clause(s); Gemini preliminary risk analysis is available for {analyzed} clause(s). Risk levels reported: {high} high, {medium} medium, and {low} low.",
        "clause": "Clause",
        "original_clause": "Original clause text",
        "predicted_category": "Predicted category",
        "category_name": "Model category",
        "top_scores": "Top 3 model scores",
        "score": "Score",
        "classification_pending": "Classification was not run for this clause.",
        "classification_failed": "Classification failed; see the app for the error details.",
        "preprocessing": "NLP preprocessing details",
        "tokenization": "Tokenization output",
        "stopwords": "Stopword decisions",
        "token": "Token",
        "decision": "Decision",
        "reason": "Reason",
        "lemmatization": "Lemmatization results",
        "source_token": "Source token",
        "lemma": "Lemma",
        "pos": "POS tags",
        "text": "Text",
        "pos_tag": "POS",
        "tag": "Tag",
        "ner": "Named entity recognition (NER)",
        "entity_type": "Entity type",
        "matcher": "Legal Matcher pattern matches",
        "pattern": "Pattern",
        "start": "Start token",
        "end": "End token",
        "processed_text": "Final processed_text passed to TF-IDF V2",
        "classifier_translation": "English translation used only as the classifier input",
        "risk_analysis": "Gemini preliminary risk analysis",
        "risk_level": "Risk level",
        "high": "HIGH",
        "medium": "MEDIUM",
        "low": "LOW",
        "indicators": "Risk indicators",
        "explanation": "Explanation",
        "recommendations": "Recommendations",
        "missing_context": "Missing context",
        "risk_pending": "Gemini risk analysis was not run for this clause.",
        "risk_failed": "Gemini risk analysis failed; see the app for the error details.",
        "none": "None returned.",
        "empty": "No data was recorded.",
        "final_summary": "Final contract summary",
        "final_summary_text": "This document summarizes the existing clause-level classifier and Gemini results. {clauses} clause(s) were extracted; {classified} were classified and {analyzed} received a Gemini risk analysis. Review the original contract and each clause with qualified counsel before relying on any result.",
        "limitations_title": "Limitations",
        "limitations_text": "The TF-IDF V2 scores are model outputs and are not calibrated legal confidence. Gemini results are preliminary risk indicators, may omit relevant context, and are not a legal opinion. This report does not replace review by a qualified lawyer.",
        "preserved": "preserved",
        "removed": "removed",
        "legal_negation": "preserved legal negation or modality",
        "combined_cannot": "combined as cannot",
        "not_stopword": "not a spaCy stopword",
        "punctuation": "punctuation",
        "spacy_stopword": "spaCy stopword",
        "download_pdf": "Download PDF report",
        "footer": "Preliminary automated contract review · Not legal advice",
        "page": "Page",
        "not_provided": "Not provided",
    },
    "Arabic": {
        "title": "تقرير تحليل مخاطر العقد",
        "subtitle": "مراجعة أولية لكل بند على حدة",
        "contract_information": "معلومات العقد",
        "source": "المصدر",
        "analysis_language": "لغة التحليل",
        "generated": "تاريخ الإنشاء",
        "analysis_summary": "ملخص التحليل",
        "clause_count": "عدد البنود المستخرجة",
        "classification_count": "البنود المصنفة",
        "risk_count": "تحليلات المخاطر المكتملة",
        "executive_summary": "الملخص التنفيذي",
        "summary_text": "يتضمن التقرير {clauses} بنداً. يتوفر تصنيف TF-IDF V2 لعدد {classified} بنداً، ويتوفر تحليل Gemini الأولي للمخاطر لعدد {analyzed} بنداً. مستويات المخاطر المسجلة: {high} مرتفعة، و{medium} متوسطة، و{low} منخفضة.",
        "clause": "البند",
        "original_clause": "نص البند الأصلي",
        "predicted_category": "الفئة المتوقعة",
        "category_name": "فئة النموذج",
        "top_scores": "أعلى ثلاث درجات للنموذج",
        "score": "الدرجة",
        "classification_pending": "لم يُجرَ تصنيف هذا البند.",
        "classification_failed": "فشل التصنيف. راجع التطبيق للاطلاع على تفاصيل الخطأ.",
        "preprocessing": "تفاصيل المعالجة المسبقة للغة",
        "tokenization": "مخرجات تقسيم النص إلى رموز",
        "stopwords": "قرارات الكلمات المستبعدة أو المحفوظة",
        "token": "الرمز",
        "decision": "القرار",
        "reason": "السبب",
        "lemmatization": "نتائج إرجاع الكلمات إلى صيغتها الأساسية",
        "source_token": "الرمز الأصلي",
        "lemma": "الصيغة الأساسية",
        "pos": "وسوم أجزاء الكلام (POS)",
        "text": "النص",
        "pos_tag": "جزء الكلام",
        "tag": "الوسم النحوي",
        "ner": "التعرّف على الكيانات المسماة (NER)",
        "entity_type": "نوع الكيان",
        "matcher": "مطابقات أنماط Legal Matcher",
        "pattern": "النمط",
        "start": "رمز البداية",
        "end": "رمز النهاية",
        "processed_text": "النص النهائي الممرر إلى TF-IDF V2",
        "classifier_translation": "الترجمة الإنجليزية المستخدمة كمدخل للمصنف فقط",
        "risk_analysis": "تحليل Gemini الأولي لمخاطر البند",
        "risk_level": "مستوى المخاطر",
        "high": "مرتفع",
        "medium": "متوسط",
        "low": "منخفض",
        "indicators": "مؤشرات المخاطر",
        "explanation": "التفسير",
        "recommendations": "التوصيات",
        "missing_context": "السياق أو المعلومات الناقصة",
        "risk_pending": "لم يُجرَ تحليل Gemini للمخاطر لهذا البند.",
        "risk_failed": "فشل تحليل Gemini للمخاطر. راجع التطبيق للاطلاع على تفاصيل الخطأ.",
        "none": "لم تُسجل نتائج.",
        "empty": "لم تُسجل بيانات.",
        "final_summary": "الملخص النهائي للعقد",
        "final_summary_text": "يلخص هذا المستند نتائج التصنيف الحالي لكل بند ونتائج Gemini المتاحة. استُخرج {clauses} بنداً؛ صُنّف {classified} بنداً وخضع {analyzed} بنداً لتحليل مخاطر من Gemini. راجع العقد الأصلي وكل بند مع محامٍ مؤهل قبل الاعتماد على أي نتيجة.",
        "limitations_title": "حدود هذا التقرير",
        "limitations_text": "درجات TF-IDF V2 هي مخرجات للنموذج وليست تقديراً قانونياً معايراً لدرجة الثقة. نتائج Gemini مؤشرات أولية للمخاطر، وقد لا تشمل السياق ذي الصلة، ولا تمثل رأياً قانونياً. لا يغني هذا التقرير عن مراجعة محامٍ مؤهل.",
        "preserved": "محفوظ",
        "removed": "مستبعد",
        "legal_negation": "محفوظ للنفي أو الدلالة القانونية الإلزامية أو الاحتمالية",
        "combined_cannot": "دُمج على هيئة cannot",
        "not_stopword": "ليست كلمة توقف وفق spaCy",
        "punctuation": "علامة ترقيم",
        "spacy_stopword": "كلمة توقف وفق spaCy",
        "download_pdf": "تنزيل تقرير PDF",
        "footer": "مراجعة آلية أولية للعقد · لا تمثل مشورة قانونية",
        "page": "الصفحة",
        "not_provided": "غير محدد",
    },
}


ARABIC_CATEGORY_LABELS = {
    "Affiliate License-Licensee": "ترخيص الشركة التابعة — المرخَّص له",
    "Affiliate License-Licensor": "ترخيص الشركة التابعة — المرخِّص",
    "Agreement Date": "تاريخ الاتفاقية",
    "Anti-Assignment": "حظر التنازل عن الحقوق أو الالتزامات",
    "Audit Rights": "حقوق التدقيق والمراجعة",
    "Cap On Liability": "حد المسؤولية",
    "Change Of Control": "تغيير السيطرة أو الملكية",
    "Competitive Restriction Exception": "استثناء من قيود المنافسة",
    "Covenant Not To Sue": "تعهد بعدم رفع دعوى",
    "Document Name": "اسم المستند",
    "Effective Date": "تاريخ السريان",
    "Exclusivity": "الحصرية",
    "Expiration Date": "تاريخ الانتهاء",
    "Governing Law": "القانون الحاكم",
    "Insurance": "التأمين",
    "Ip Ownership Assignment": "التنازل عن ملكية الملكية الفكرية",
    "Irrevocable Or Perpetual License": "ترخيص دائم أو غير قابل للإلغاء",
    "Joint Ip Ownership": "الملكية المشتركة للملكية الفكرية",
    "License Grant": "منح الترخيص",
    "Liquidated Damages": "التعويضات المحددة مسبقاً",
    "Minimum Commitment": "الحد الأدنى للالتزام",
    "Most Favored Nation": "شرط الطرف الأكثر تفضيلاً",
    "No-Solicit Of Customers": "حظر استقطاب العملاء",
    "No-Solicit Of Employees": "حظر استقطاب الموظفين",
    "Non-Compete": "عدم المنافسة",
    "Non-Disparagement": "عدم الإساءة أو الانتقاص من السمعة",
    "Non-Transferable License": "ترخيص غير قابل للتحويل",
    "Notice Period To Terminate Renewal": "مهلة الإشعار بإنهاء التجديد",
    "Parties": "أطراف الاتفاقية",
    "Post-Termination Services": "الخدمات بعد الإنهاء",
    "Price Restrictions": "قيود الأسعار",
    "Renewal Term": "مدة التجديد",
    "Revenue/Profit Sharing": "تقاسم الإيرادات أو الأرباح",
    "Rofr/Rofo/Rofn": "حق الرفض أو العرض أو التفاوض الأول",
    "Source Code Escrow": "إيداع الشفرة المصدرية لدى طرف ثالث",
    "Termination For Convenience": "الإنهاء للملاءمة",
    "Third Party Beneficiary": "مستفيد من الغير",
    "Uncapped Liability": "مسؤولية غير محدودة",
    "Unlimited/All-You-Can-Eat-License": "ترخيص غير محدود الاستخدام",
    "Volume Restriction": "قيود الحجم أو الكمية",
    "Warranty Duration": "مدة الضمان",
}


def _font_paths() -> tuple[Path, Path]:
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates = [
        (windows / "arial.ttf", windows / "arialbd.ttf"),
        (windows / "tahoma.ttf", windows / "tahomabd.ttf"),
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
         Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
        (Path("/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf"),
         Path("/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf")),
        (Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
         Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")),
    ]
    for regular, bold in candidates:
        if regular.is_file() and bold.is_file():
            return regular, bold
    raise RuntimeError(
        "No suitable TrueType font was found. Install an Arabic-capable font such as "
        "Arial, Tahoma, DejaVu Sans, or Noto Sans Arabic."
    )


def _json_value(value: Any, fallback: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str) or not value.strip():
        return fallback
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return fallback


def _value_text(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value if value is not None else "")


def _category_label(category: str, language: str) -> str:
    if language == "Arabic":
        return f"{ARABIC_CATEGORY_LABELS.get(category, 'فئة التصنيف')} ({category})"
    return category


def _risk_level_label(value: Any, labels: dict[str, str]) -> str:
    level = str(value or "MEDIUM").upper()
    if level == "HIGH":
        return f"{labels['high']} (HIGH)" if labels["high"] != "HIGH" else "HIGH"
    if level == "LOW":
        return f"{labels['low']} (LOW)" if labels["low"] != "LOW" else "LOW"
    return f"{labels['medium']} (MEDIUM)" if labels["medium"] != "MEDIUM" else "MEDIUM"


def _localized_stopword_value(value: Any, field: str, labels: dict[str, str]) -> str:
    raw = str(value if value is not None else "")
    if labels is REPORT_LABELS["English"]:
        return raw
    if field == "decision":
        return labels.get(raw, raw)
    translations = {
        "punctuation": labels["punctuation"],
        "spaCy stopword": labels["spacy_stopword"],
        "legal negation": labels["legal_negation"],
        "combined as cannot": labels["combined_cannot"],
        "preserved legal negation/modality": labels["legal_negation"],
        "not a spaCy stopword": labels["not_stopword"],
    }
    return translations.get(raw, raw)


def _configure_shaping(pdf: Any, language: str) -> None:
    if language == "Arabic":
        pdf.set_text_shaping(
            use_shaping_engine=True,
            direction="rtl",
            script="arab",
            language="ara",
        )
    else:
        pdf.set_text_shaping(
            use_shaping_engine=True,
            direction="ltr",
            script="latn",
            language="eng",
        )


def build_pdf_report(
    report_rows: list[dict[str, Any]],
    language: str,
    contract_source: str = "",
) -> bytes:
    """Return a PDF from existing analysis results without running analysis."""
    try:
        from fpdf import FPDF
        from fpdf.enums import XPos, YPos
    except ImportError as error:
        raise RuntimeError("PDF export needs fpdf2 and uharfbuzz. Install project requirements first.") from error

    if language not in REPORT_LABELS:
        raise ValueError("Report language must be English or Arabic.")
    if language == "Arabic":
        try:
            import uharfbuzz  # noqa: F401
        except ImportError as error:
            raise RuntimeError("Arabic PDF layout needs uharfbuzz for Arabic text shaping.") from error

    labels = REPORT_LABELS[language]
    rtl = language == "Arabic"
    alignment = "R" if rtl else "L"
    regular_path, bold_path = _font_paths()
    rows = report_rows if isinstance(report_rows, list) else []
    classified = sum(
        isinstance(row.get("classification"), dict)
        and "error" not in row["classification"]
        for row in rows
    )
    analyzed = sum(
        isinstance(row.get("gemini_risk_analysis"), dict)
        and "error" not in row["gemini_risk_analysis"]
        for row in rows
    )
    levels = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for row in rows:
        risk = row.get("gemini_risk_analysis")
        if isinstance(risk, dict) and "error" not in risk:
            level = str(risk.get("risk_level", "MEDIUM")).upper()
            levels[level if level in levels else "MEDIUM"] += 1

    class ReportPDF(FPDF):
        def footer(self) -> None:
            self.set_y(-13)
            self.set_draw_color(207, 216, 220)
            self.set_line_width(0.35)
            self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
            self.set_y(-10.5)
            self.set_font("LegalReport", size=7)
            self.set_text_color(84, 110, 122)
            _configure_shaping(self, language)
            footer_text = f"{labels['footer']}   ·   {labels['page']} {self.page_no()}"
            self.cell(0, 4, footer_text, align=alignment)

    pdf = ReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(15, 16, 15)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_title(labels["title"])
    pdf.set_author("Legal Contract Risk Analyzer")
    pdf.set_subject(labels["subtitle"])
    pdf.add_font("LegalReport", fname=str(regular_path))
    pdf.add_font("LegalReport", style="B", fname=str(bold_path))
    _configure_shaping(pdf, language)

    def write_text(
        text: Any,
        *,
        size: float = 9,
        bold: bool = False,
        color: tuple[int, int, int] = (38, 50, 56),
        line_height: float = 4.8,
        border: int | str = 0,
        fill: bool = False,
        after: float = 1.5,
        align: str | None = None,
    ) -> None:
        value = str(text if text is not None else "")
        if not value:
            value = " "
        pdf.set_font("LegalReport", style="B" if bold else "", size=size)
        pdf.set_text_color(*color)
        pdf.multi_cell(
            0,
            line_height,
            value,
            border=border,
            align=align or alignment,
            fill=fill,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
            padding=2 if border or fill else 0,
        )
        if after:
            pdf.ln(after)

    def section(text: str) -> None:
        pdf.set_fill_color(231, 239, 242)
        pdf.set_draw_color(38, 113, 136)
        pdf.set_font("LegalReport", style="B", size=12)
        pdf.set_text_color(18, 48, 74)
        pdf.multi_cell(
            0,
            8,
            text,
            border="B",
            align=alignment,
            fill=True,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
            padding=2,
        )
        pdf.ln(2)

    def label(text: str) -> None:
        if pdf.will_page_break(13):
            pdf.add_page()
        write_text(text, size=9, bold=True, color=(21, 94, 117), line_height=4.7, after=0.7)

    def records(
        heading: str,
        values: Any,
        fields: list[tuple[str, str]],
        translate_value: Any = None,
    ) -> None:
        label(heading)
        if not isinstance(values, list) or not values:
            write_text(labels["empty"], size=8, color=(84, 110, 122), after=1)
            return
        for item in values:
            if not isinstance(item, dict):
                write_text(_value_text(item), size=8, after=0.5)
                continue
            parts = []
            for field, label_key in fields:
                value = item.get(field, "")
                if translate_value:
                    value = translate_value(value, field)
                parts.append(f"{labels[label_key]}: {_value_text(value)}")
            write_text("   ·   ".join(parts), size=7.8, line_height=4.2, after=0.5)

    pdf.add_page()
    write_text(labels["title"], size=20, bold=True, color=(18, 48, 74), line_height=9, after=1)
    write_text(labels["subtitle"], size=10, color=(84, 110, 122), line_height=5, after=3)
    pdf.set_draw_color(42, 113, 136)
    pdf.set_line_width(0.7)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(3)

    section(labels["contract_information"])
    source = contract_source.strip() or labels["not_provided"]
    selected_language = "English" if language == "English" else "العربية"
    for field, value in (
        ("source", source),
        ("analysis_language", selected_language),
        ("generated", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")),
    ):
        write_text(f"{labels[field]}: {value}", size=8.5, line_height=4.6, after=0.7)

    section(labels["analysis_summary"])
    for field, value in (
        ("clause_count", len(rows)),
        ("classification_count", classified),
        ("risk_count", analyzed),
    ):
        write_text(f"{labels[field]}: {value}", size=8.5, line_height=4.6, after=0.7)
    label(labels["executive_summary"])
    write_text(
        labels["summary_text"].format(
            clauses=len(rows), classified=classified, analyzed=analyzed,
            high=levels["HIGH"], medium=levels["MEDIUM"], low=levels["LOW"],
        ),
        size=8.7,
        line_height=4.8,
    )

    for index, row in enumerate(rows, start=1):
        number = row.get("clause_number", index)
        section(f"{labels['clause']} {number}")
        label(labels["original_clause"])
        write_text(row.get("original_clause", ""), size=9, line_height=5, border=1, fill=True, after=2)

        classification = row.get("classification")
        label(labels["predicted_category"])
        if not isinstance(classification, dict):
            write_text(labels["classification_pending"])
        elif "error" in classification:
            write_text(labels["classification_failed"])
        else:
            predicted = str(classification.get("predicted_category", ""))
            write_text(_category_label(predicted, language), bold=True)
            top_predictions = classification.get("top_predictions", [])
            if isinstance(top_predictions, list) and top_predictions:
                label(labels["top_scores"])
                for prediction in top_predictions[:3]:
                    if not isinstance(prediction, dict):
                        continue
                    category = str(prediction.get("category", ""))
                    try:
                        score = f"{float(prediction.get('score', 0.0)) * 100:.2f}%"
                    except (TypeError, ValueError):
                        score = str(prediction.get("score", ""))
                    write_text(f"{_category_label(category, language)}: {score}", size=8.5, after=0.4)

            preprocessing = classification.get("preprocessing")
            if isinstance(preprocessing, dict):
                section(labels["preprocessing"])
                if classification.get("classification_translation_used"):
                    label(labels["classifier_translation"])
                    write_text(classification.get("model_input_text", ""), size=8.5, border=1, fill=True)

                label(labels["tokenization"])
                tokens = _json_value(preprocessing.get("tokenization"), [])
                token_text = " | ".join(str(token) for token in tokens) if isinstance(tokens, list) else _value_text(tokens)
                write_text(token_text or labels["empty"], size=8, after=1)

                stopword_rows = _json_value(preprocessing.get("stopword_results"), [])
                records(
                    labels["stopwords"], stopword_rows,
                    [("token", "token"), ("decision", "decision"), ("reason", "reason")],
                    lambda value, field: _localized_stopword_value(value, field, labels),
                )
                records(
                    labels["lemmatization"],
                    _json_value(preprocessing.get("lemmatization_results"), []),
                    [("source", "source_token"), ("lemma", "lemma")],
                )
                records(
                    labels["pos"],
                    _json_value(preprocessing.get("token_pos"), []),
                    [("text", "text"), ("pos", "pos_tag"), ("tag", "tag"), ("lemma", "lemma")],
                )
                records(
                    labels["ner"],
                    _json_value(preprocessing.get("entities"), []),
                    [("text", "text"), ("label", "entity_type")],
                )
                records(
                    labels["matcher"],
                    _json_value(preprocessing.get("matcher_matches"), []),
                    [("pattern", "pattern"), ("text", "text"), ("start", "start"), ("end", "end")],
                )
                label(labels["processed_text"])
                write_text(
                    preprocessing.get("processed_text", "") or labels["empty"],
                    size=8,
                    line_height=4.4,
                    border=1,
                    fill=True,
                    after=1.5,
                )

        section(labels["risk_analysis"])
        risk = row.get("gemini_risk_analysis")
        if not isinstance(risk, dict):
            write_text(labels["risk_pending"])
        elif "error" in risk:
            write_text(labels["risk_failed"])
        else:
            write_text(
                f"{labels['risk_level']}: {_risk_level_label(risk.get('risk_level'), labels)}",
                bold=True,
            )
            for field, label_key in (
                ("risk_indicators", "indicators"),
                ("explanation", "explanation"),
                ("recommendations", "recommendations"),
                ("missing_context", "missing_context"),
            ):
                label(labels[label_key])
                value = risk.get(field, [])
                if isinstance(value, list):
                    if value:
                        for item in value:
                            write_text(f"• {item}", size=8.7, line_height=4.7, after=0.5)
                    else:
                        write_text(labels["none"], size=8.5)
                else:
                    write_text(value or labels["none"], size=8.7)

    section(labels["final_summary"])
    write_text(
        labels["final_summary_text"].format(
            clauses=len(rows), classified=classified, analyzed=analyzed
        ),
        size=9,
        line_height=5,
    )
    label(labels["limitations_title"])
    write_text(labels["limitations_text"], size=8.7, line_height=4.8, border=1, fill=True)

    # FPDF2 embeds TrueType font mappings and applies HarfBuzz plus the Unicode
    # bidirectional algorithm, preserving logical Unicode text in the PDF.
    return bytes(pdf.output())
