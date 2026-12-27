
import json
from pathlib import Path

# =====================================
# 1. Project paths
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"

V2_PATH = REPORT_DIR / "tfidf_v2_results.json"
BERT_PATH = REPORT_DIR / "sentence_bert_results.json"

# =====================================
# 2. Load model results
# =====================================

with open(V2_PATH, "r", encoding="utf-8") as file:
    tfidf = json.load(file)

with open(BERT_PATH, "r", encoding="utf-8") as file:
    bert = json.load(file)

# =====================================
# 3. Compare models
# =====================================

models = {
    "TF-IDF V2": tfidf,
    "Sentence-BERT": bert
}

metrics = ["accuracy", "macro_f1", "weighted_f1"]

print("\n========== MAIN MODELS COMPARISON ==========\n")

print(f"{'Metric':<15}{'TF-IDF V2':<18}{'Sentence-BERT':<18}")
print("-" * 51)

for metric in metrics:
    value1 = tfidf[metric]
    value2 = bert[metric]

    print(f"{metric:<15}{value1:<18.4f}{value2:<18.4f}")

# =====================================
# 4. Calculate differences
# =====================================

print("\n========== PERFORMANCE DIFFERENCE ==========\n")

for metric in metrics:
    difference = tfidf[metric] - bert[metric]
    print(f"{metric}: {difference:+.4f}")

# =====================================
# 5. Save comparison report
# =====================================

comparison = {
    "models": models,
    "differences": {
        metric: float(tfidf[metric] - bert[metric])
        for metric in metrics
    }
}

output_path = REPORT_DIR / "main_models_comparison.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(comparison, file, indent=4, ensure_ascii=False)

print("\nComparison saved to:", output_path)
print("\nComparison completed successfully!")
