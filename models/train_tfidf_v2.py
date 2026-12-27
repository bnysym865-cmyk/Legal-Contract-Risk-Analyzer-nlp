
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =====================================
# 1. Project paths
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "processed_clauses.csv"
MODEL_DIR = PROJECT_ROOT / "models" / "saved"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "tfidf_v2_logistic_regression.joblib"
REPORT_PATH = REPORT_DIR / "tfidf_v2_results.json"

# =====================================
# 2. Load dataset
# =====================================

df = pd.read_csv(DATA_PATH)

required_columns = ["contract", "category", "processed_text"]
missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required_columns).copy()

for col in required_columns:
    df[col] = df[col].astype(str).str.strip()

df = df[
    (df["contract"] != "") &
    (df["category"] != "") &
    (df["processed_text"] != "")
].copy()

# Keep categories with at least 2 samples
counts = df["category"].value_counts()
valid_categories = counts[counts >= 2].index
df = df[df["category"].isin(valid_categories)].copy()

print("Dataset loaded successfully!")
print("Total clauses:", len(df))
print("Number of categories:", df["category"].nunique())

# =====================================
# 3. Split by contract
# =====================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(df, groups=df["contract"])
)

train_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()

shared_categories = (
    set(train_df["category"]) &
    set(test_df["category"])
)

train_df = train_df[
    train_df["category"].isin(shared_categories)
].copy()

test_df = test_df[
    test_df["category"].isin(shared_categories)
].copy()

X_train = train_df["processed_text"]
X_test = test_df["processed_text"]

y_train = train_df["category"]
y_test = test_df["category"]

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Shared categories:", len(shared_categories))

# =====================================
# 4. Improved TF-IDF
# =====================================

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.98,
    max_features=100000,
    sublinear_tf=True,
    strip_accents="unicode"
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# =====================================
# 5. Improved Logistic Regression
# =====================================

model = LogisticRegression(
    C=2.0,
    max_iter=3000,
    class_weight="balanced",
    solver="lbfgs",
    random_state=42
)

print("\nTraining Model V2...")
model.fit(X_train_vec, y_train)

# =====================================
# 6. Evaluation
# =====================================

y_pred = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

print("\n========== MODEL V2 RESULTS ==========")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1-score: {macro_f1:.4f}")
print(f"Weighted F1-score: {weighted_f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

# =====================================
# 7. Save model
# =====================================

joblib.dump(
    {
        "model": model,
        "vectorizer": vectorizer
    },
    MODEL_PATH
)

# =====================================
# 8. Save evaluation report
# =====================================

report_data = {
    "model": "TF-IDF V2 + Logistic Regression",
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "number_of_categories": len(shared_categories),
    "classification_report": report,
    "confusion_matrix": confusion_matrix(
        y_test, y_pred
    ).tolist(),
    "category_labels": sorted(shared_categories)
}

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    json.dump(
        report_data,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nModel saved to:", MODEL_PATH)
print("Results saved to:", REPORT_PATH)
print("\nModel V2 training completed successfully!")
