
import json
import joblib
import pandas as pd

from pathlib import Path
from sentence_transformers import SentenceTransformer

from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ----------------------------------
# 1. Project paths
# ----------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "processed_clauses.csv"
MODEL_DIR = PROJECT_ROOT / "models" / "saved"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "sentence_bert_logistic_regression.joblib"
REPORT_PATH = REPORT_DIR / "sentence_bert_results.json"

# ----------------------------------
# 2. Load dataset
# ----------------------------------

df = pd.read_csv(DATA_PATH)

required_columns = ["contract", "category", "processed_text"]
missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required_columns).copy()

df["processed_text"] = df["processed_text"].astype(str).str.strip()
df["category"] = df["category"].astype(str).str.strip()
df["contract"] = df["contract"].astype(str).str.strip()

df = df[
    (df["processed_text"] != "") &
    (df["category"] != "") &
    (df["contract"] != "")
].copy()

# Keep categories with at least 2 samples
counts = df["category"].value_counts()
valid_categories = counts[counts >= 2].index
df = df[df["category"].isin(valid_categories)].copy()

print("Dataset loaded successfully!")
print("Total clauses:", len(df))
print("Number of categories:", df["category"].nunique())

# ----------------------------------
# 3. Split by contract
# Same split settings as Model 1
# ----------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(
        df,
        groups=df["contract"]
    )
)

train_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()

# Keep categories present in both sets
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

X_train = train_df["processed_text"].tolist()
X_test = test_df["processed_text"].tolist()

y_train = train_df["category"].tolist()
y_test = test_df["category"].tolist()

labels = sorted(shared_categories)

print("\nData split completed!")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Shared categories:", len(labels))

# ----------------------------------
# 4. Load Sentence-BERT
# ----------------------------------

embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"

print("\nLoading Sentence-BERT model...")

embedding_model = SentenceTransformer(embedding_model_name)

# ----------------------------------
# 5. Generate sentence embeddings
# ----------------------------------

print("\nCreating training embeddings...")

X_train_embeddings = embedding_model.encode(
    X_train,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True
)

print("\nCreating testing embeddings...")

X_test_embeddings = embedding_model.encode(
    X_test,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True
)

# ----------------------------------
# 6. Train Logistic Regression
# ----------------------------------

print("\nTraining Sentence-BERT classifier...")

classifier = LogisticRegression(
    max_iter=2000,
    random_state=42
)

classifier.fit(X_train_embeddings, y_train)

# ----------------------------------
# 7. Evaluate model
# ----------------------------------

print("\nEvaluating model...")

y_pred = classifier.predict(X_test_embeddings)

accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)
weighted_f1 = f1_score(
    y_test, y_pred, average="weighted", zero_division=0
)

report = classification_report(
    y_test,
    y_pred,
    labels=labels,
    target_names=labels,
    output_dict=True,
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("\n========== MODEL 2 RESULTS ==========")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1-score: {macro_f1:.4f}")
print(f"Weighted F1-score: {weighted_f1:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=labels,
        zero_division=0
    )
)

# ----------------------------------
# 8. Save model
# ----------------------------------

joblib.dump(
    {
        "classifier": classifier,
        "embedding_model_name": embedding_model_name,
        "categories": labels
    },
    MODEL_PATH
)

# ----------------------------------
# 9. Save evaluation report
# ----------------------------------

report_data = {
    "model": "Sentence-BERT + Logistic Regression",
    "embedding_model": embedding_model_name,
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "number_of_categories": len(labels),
    "classification_report": report,
    "confusion_matrix": cm.tolist(),
    "category_labels": labels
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
print("\nModel 2 training completed successfully!")
