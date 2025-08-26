from pathlib import Path
import pandas as pd
import numpy as np

SRC = Path("data/merged_issues_cleaned.csv")   # from Step 1 output
DST = Path("data/merged_issues_embedding_ready.csv")

# params
MISSING_DROP_THRESH = 0.95     # drop cols with >=95% missing
MAX_NOTES_CHARS = 3000         # trim Last notes to avoid massive chunks

# columns we ALWAYS keep if present
KEEP_COLS = {
    "#","ID","Project","Status","Priority","Subject","Description","Last notes",
    "Author","Assignee","Created","Updated","Tags"
}

print(f"Loading {SRC} ...")
df = pd.read_csv(SRC, encoding="utf-8-sig")

# 1) Ensure text columns are strings, not NaN
for c in ["Subject","Description","Last notes"]:
    if c in df.columns:
        df[c] = df[c].fillna("").astype(str)

# 2) Drop very sparse columns (>=95% missing) EXCEPT those we want to keep
missing_ratio = df.isna().mean()
to_drop = [c for c, r in missing_ratio.items() if (r >= MISSING_DROP_THRESH and c not in KEEP_COLS)]
if to_drop:
    print(f"Dropping sparse columns ({len(to_drop)}): {to_drop}")
    df = df.drop(columns=to_drop)

# 3) De-duplicate by Subject + Description
if {"Subject","Description"}.issubset(df.columns):
    before = len(df)
    df = df.drop_duplicates(subset=["Subject","Description"], keep="first")
    after = len(df)
    print(f"De-duplicated Subject+Description: {before-after} rows removed.")

# 4) Trim very long Last notes
if "Last notes" in df.columns:
    df["Last notes"] = df["Last notes"].apply(lambda x: x[:MAX_NOTES_CHARS] if isinstance(x, str) else "")

# 5) Remove rows with no meaningful text (both empty)
if {"Subject","Description"}.issubset(df.columns):
    before = len(df)
    mask_nonempty = (df["Subject"].str.strip()!="") | (df["Description"].str.strip()!="")
    df = df[mask_nonempty].copy()
    after = len(df)
    print(f"Removed empty-text rows: {before-after}")

# 6) Build a simple preview-friendly content column (optional, handy for checks)
def compose_content(row):
    parts = []
    subj = row.get("Subject","").strip()
    desc = row.get("Description","").strip()
    notes = row.get("Last notes","").strip()
    if subj: parts.append(subj)
    if desc: parts.append(desc)
    if notes: parts.append(f"[Last notes]\n{notes}")
    return "\n\n".join(parts).strip()

df["content_preview"] = df.apply(compose_content, axis=1)

# 7) Ensure we have a stable ID column for later (embedder will use meta)
if "#" not in df.columns and "ID" not in df.columns:
    df.insert(0, "#", [f"row-{i}" for i in range(len(df))])

# 8) Save
df.to_csv(DST, index=False, encoding="utf-8-sig")
print(f"Saved: {DST}  (rows={len(df)}, cols={len(df.columns)})")
