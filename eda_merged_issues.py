import pandas as pd
import numpy as np
from pathlib import Path

# Path to your CSV
csv_path = Path("data/merged_issues.csv")

# Read CSV
try:
    df = pd.read_csv(csv_path, encoding="utf-8")
except UnicodeDecodeError:
    df = pd.read_csv(csv_path, encoding="ISO-8859-1")

print("\n--- Basic Info ---")
print(f"Shape: {df.shape}")
print("\nColumns:", df.columns.tolist())

print("\n--- Missing Values (%) ---")
print(df.isnull().mean() * 100)

# Check ID uniqueness
if "#" in df.columns:
    print("\nUnique IDs:", df["#"].nunique(), "/", len(df))
else:
    print("\nNo '#' column found.")

# Basic stats for text fields
for col in ["Subject", "Description", "Last notes"]:
    if col in df.columns:
        df[col] = df[col].fillna("")
        df[col + "_len"] = df[col].apply(len)
        print(f"\nColumn: {col}")
        print("Avg length:", df[col + "_len"].mean())
        print("Max length:", df[col + "_len"].max())

# Duplicates check
if all(c in df.columns for c in ["Subject", "Description"]):
    dupes = df.duplicated(subset=["Subject", "Description"]).sum()
    print("\nDuplicate rows (Subject+Description):", dupes)

# Save cleaned version (just replacing NaNs with empty strings)
df_clean = df.replace({np.nan: ""})
clean_path = Path("data/merged_issues_cleaned.csv")
df_clean.to_csv(clean_path, index=False)
print(f"\nCleaned CSV saved to {clean_path}")
