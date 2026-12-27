
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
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

MODEL_PATH = MODEL_DIR / "tfidf_v4_logistic_regression.joblib"
REPORT_PATH = REPORT_DIR / "tfidf_v4_results.json"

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

groups_train = train_df["contract"]

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Shared categories:", len(shared_categories))

# =====================================
# 4. Create Pipeline
# =====================================

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_df=0.98,
        max_features=100000,
        sublinear_tf=True,
        strip_accents="unicode"
    )),
    ("classifier", LogisticRegression(
        max_iter=3000,
        solver="lbfgs",
        random_state=42
    ))
])

# =====================================
# 5. Grid Search Parameters
# =====================================

param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2],
    "classifier__C": [0.5, 1.0, 2.0],
    "classifier__class_weight": ["balanced", None]
}

cv = GroupKFold(n_splits=3)

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=2,
    refit=True
)

# =====================================
# 6. Train and Find Best Parameters
# =====================================

print("\nStarting GridSearchCV...")
print("This may take some time.")

grid_search.fit(
    X_train,
    y_train,
    groups=groups_train
)

best_model = grid_search.best_estimator_

print("\n========== BEST PARAMETERS ==========")
print(grid_search.best_params_)

print("\nBest Cross-Validation Macro F1:")
print(round(grid_search.best_score_, 4))

# =====================================
# 7. Final Evaluation
# =====================================

y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

print("\n========== MODEL V4 RESULTS ==========")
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
# 8. Save Model
# =====================================

joblib.dump(best_model, MODEL_PATH)

# =====================================
# 9. Save Results
# =====================================

report_data = {
    "model": "TF-IDF V4 + Logistic Regression + GridSearchCV",
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "best_cv_macro_f1": float(grid_search.best_score_),
    "best_parameters": grid_search.best_params_,
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "number_of_categories": len(shared_categories),
    "classification_report": report,
    "confusion_matrix": confusion_matrix(
        y_test,
        y_pred,
        labels=sorted(shared_categories)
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
print("\nModel V4 training completed successfully!")
