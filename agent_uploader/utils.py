import re
import pandas as pd

# ---------- helpers ----------

def _norm(name: str) -> str:
    """Normalize header names: lowercase, strip, remove non-alphanum."""
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())

SUBJECT_KEYS = {"subject", "title", "summary"}
DESC_KEYS    = {"description", "lastnotes", "details", "body", "notes"}

def _read_csv_windows(csv_path: str) -> pd.DataFrame:
    """Read CSV trying common Windows/Excel encodings."""
    last_err = None
    for enc in ("utf-8", "utf-8-sig", "cp1252"):
        try:
            return pd.read_csv(csv_path, encoding=enc)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed to read CSV at {csv_path}: {last_err}")

def _choose_columns(df: pd.DataFrame):
    """Pick subject/description columns by normalized header names."""
    norm_map = {_norm(c): c for c in df.columns}
    subj_col = next((norm_map[k] for k in SUBJECT_KEYS if k in norm_map), None)
    desc_col = next((norm_map[k] for k in DESC_KEYS if k in norm_map), None)
    if desc_col is None and "lastnotes" in norm_map:
        desc_col = norm_map["lastnotes"]
    return subj_col, desc_col, norm_map

def _s(v):
    """JSON-safe string: NaN/None -> '', else stripped string."""
    return "" if pd.isna(v) else str(v).strip()

# ---------- public API ----------

def detect_columns(csv_path: str):
    df = _read_csv_windows(csv_path)
    subj_col, desc_col, norm_map = _choose_columns(df)
    # detect_columns only returns column names & counts, which are JSON-safe
    return {
        "columns_found": list(df.columns),
        "normalized_map": norm_map,
        "subject_column": subj_col,
        "description_column": desc_col,
        "row_count": int(len(df)),
    }

def load_and_prepare_documents(csv_path: str):
    """
    Build JSON-safe preview docs:
      content = Subject + '\n' + Description (or Last notes)
      metadata = selected fields only, NaN -> ''
    """
    df = _read_csv_windows(csv_path)
    subj_col, desc_col, _ = _choose_columns(df)

    if subj_col is None and desc_col is None:
        raise ValueError("Could not find a subject/description column.")

    docs = []
    for _, row in df.iterrows():
        subject     = _s(row.get(subj_col, "")) if subj_col else ""
        description = _s(row.get(desc_col, "")) if desc_col else ""
        content     = (subject + "\n" + description).strip()

        meta = {
            "id":        _s(row.get("#", row.get("ID", ""))),
            "project":   _s(row.get("Project", "")),
            "status":    _s(row.get("Status", "")),
            "priority":  _s(row.get("Priority", "")),
            "author":    _s(row.get("Author", "")),
            "assignee":  _s(row.get("Assignee", "")),
            "created":   _s(row.get("Created", "")),
            "updated":   _s(row.get("Updated", "")),
            "tags":      _s(row.get("Tags", "")),
        }

        docs.append({"content": content, "metadata": meta})

    return docs
