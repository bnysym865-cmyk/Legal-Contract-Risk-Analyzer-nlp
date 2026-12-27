
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "processed_clauses.csv"

df = pd.read_csv(DATA_PATH)

counts = df["category"].value_counts()

print("\n========== CATEGORY DISTRIBUTION ==========")
print(counts.to_string())

print("\n========== CATEGORIES WITH FEW SAMPLES ==========")
print(counts[counts < 50].to_string())

print("\nTotal samples:", len(df))
print("Total categories:", df["category"].nunique())
