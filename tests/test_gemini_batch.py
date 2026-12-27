from legal_contract_risk_analyzer.gemini_retry import analyze_pending_gemini_clauses


def test_preserves_successful_results_and_retries_only_failed_or_new_clauses():
    results = {
        "done": {"risk_level": "LOW", "explanation": "already completed"},
        "failed": {"error": "429 RESOURCE_EXHAUSTED"},
    }
    analyzed = []
    progress = []

    def analyze(text):
        analyzed.append(text)
        return {"risk_level": "MEDIUM", "explanation": f"reviewed {text}"}

    preserved = analyze_pending_gemini_clauses(
        [("done", "keep this"), ("failed", "retry this"), ("new", "new clause")],
        results,
        analyze,
        on_progress=progress.append,
    )

    assert preserved == 1
    assert analyzed == ["retry this", "new clause"]
    assert results["done"]["explanation"] == "already completed"
    assert results["failed"]["risk_level"] == "MEDIUM"
    assert results["new"]["risk_level"] == "MEDIUM"
    assert progress == [1 / 3, 2 / 3, 1.0]


def test_failed_clause_error_does_not_discard_other_successful_results():
    results = {"done": {"risk_level": "LOW"}}

    def analyze(text):
        raise RuntimeError("temporary Gemini error")

    analyze_pending_gemini_clauses(
        [("done", "completed before"), ("retry", "needs another attempt")],
        results,
        analyze,
    )

    assert results["done"] == {"risk_level": "LOW"}
    assert results["retry"] == {"error": "temporary Gemini error"}
