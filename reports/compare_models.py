
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"

FILES = {
    "TF-IDF V1": REPORT_DIR / "tfidf_results.json",
    "Sentence-BERT": REPORT_DIR / "sentence_bert_results.json",
    "TF-IDF V2": REPORT_DIR / "tfidf_v2_results.json",
}

metrics = ["accuracy", "macro_f1", "weighted_f1"]

results = {}

for model_name, file_path in FILES.items():
    if not file_path.exists():
        raise FileNotFoundError(f"Report not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as file:
        results[model_name] = json.load(file)

print("\n========== MODEL COMPARISON ==========\n")

print(f"{'Metric':<15}", end="")
for model_name in results:
    print(f"{model_name:>18}", end="")
print()

print("-" * (15 + 18 * len(results)))

for metric in metrics:
    print(f"{metric:<15}", end="")
    for model_name in results:
        value = results[model_name].get(metric)
        print(f"{value:>18.4f}", end="")
    print()

print("\n========== BEST MODEL ==========")

for metric in metrics:
    best_model = max(
        results,
        key=lambda name: results[name].get(metric, 0)
    )
    print(f"Best {metric}: {best_model}")

print("\nComparison completed successfully!")
