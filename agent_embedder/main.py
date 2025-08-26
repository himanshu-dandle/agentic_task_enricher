from fastapi import FastAPI, HTTPException, Query
from pathlib import Path
from dotenv import load_dotenv
import os
import pandas as pd
from typing import List, Optional

from sentence_transformers import SentenceTransformer
import chromadb

app = FastAPI(title="Embedder Agent", version="0.1.0")

# ---------- config ----------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

CSV_PATH       = os.getenv("CSV_PATH", r"data\merged_issues_embedding_ready.csv")
CHROMA_DIR     = os.getenv("CHROMA_DIR", "chroma_store")
COLLECTION_NAME= os.getenv("COLLECTION_NAME", "tasks_collection")
EMBED_MODEL    = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# ---------- init ----------
client = chromadb.PersistentClient(path=str(PROJECT_ROOT / CHROMA_DIR))
collection = client.get_or_create_collection(COLLECTION_NAME)
model = SentenceTransformer(EMBED_MODEL)

# ---------- helpers ----------
def _jsonsafe(v):
    if v is None:
        return None
    s = str(v)
    return s

def _row_to_doc(row: pd.Series) -> str:
    # same content recipe used during ingest
    subj = _jsonsafe(row.get("Subject", "")) or ""
    desc = _jsonsafe(row.get("Description", "")) or ""
    return (subj + "\n" + desc).strip()

# ---------- routes ----------
@app.get("/")
def root():
    return {
        "message": "Embedder Agent is running!",
        "csv_path": str((PROJECT_ROOT / CSV_PATH).resolve()),
        "collection": COLLECTION_NAME,
        "chroma_dir": str(PROJECT_ROOT / CHROMA_DIR)
    }

@app.post("/ingest")
def ingest(
    batch_size: int = 128,          # encode batch size (model.encode)
    limit: int | None = None,       # ingest only first N rows (for tests)
    chunk: int = 1000,              # how many items to send to Chroma per add/upsert
    clean_full: bool = False        # if True, wipe collection before ingest
):
    """
    Read CSV, embed with SentenceTransformer, and write to ChromaDB in CHUNKS.
    Avoids 'batch size > max' errors from Chroma by chunking writes.
    Uses upsert to be safe if some IDs already exist (e.g., from earlier test ingest).
    """
    try:
        csv_full_path = (PROJECT_ROOT / CSV_PATH).resolve()
        if not csv_full_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_full_path}")

        df = pd.read_csv(csv_full_path, encoding="utf-8-sig")
        if limit:
            df = df.head(int(limit))

        # Optional: wipe collection for a clean full ingest
        if clean_full:
            try:
                collection.delete(where={})  # clears everything in this collection
            except Exception:
                pass  # ignore if version doesn't support where={}

        # Build docs (Subject + Description) exactly like before
        docs = (df["Subject"].fillna("").astype(str) + "\n" +
                df["Description"].fillna("").astype(str)).str.strip().tolist()
        ids = df.index.astype(str).tolist()
        metas = df.to_dict(orient="records")

        n = len(docs)
        total = 0

        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            sub_docs  = docs[start:end]
            sub_ids   = ids[start:end]
            sub_metas = metas[start:end]

            # Encode this chunk (the model will internally use batch_size)
            sub_emb = model.encode(sub_docs, batch_size=batch_size, show_progress_bar=True)

            # Use upsert to avoid duplicate-ID errors if some were already added
            collection.upsert(
                documents=sub_docs,
                embeddings=sub_emb,
                metadatas=sub_metas,
                ids=sub_ids
            )
            total += (end - start)

        return {"ingested": total, "collection": COLLECTION_NAME, "store": CHROMA_DIR}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")


@app.get("/stats")
def stats():
    try:
        # simple probe: do a tiny query to ensure the collection responds
        res = collection.peek(limit=1)
        ct = 0
        # not all Chroma versions expose a total count; approximate if possible
        # fallback to presence of persisted dir
        return {
            "collection": COLLECTION_NAME,
            "store": CHROMA_DIR,
            "peeked": len(res["ids"]) if isinstance(res, dict) and "ids" in res else 0,
            "persist_path": str(PROJECT_ROOT / CHROMA_DIR),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/search")
def search(
    q: str = Query(..., description="Query text"),
    k: int = Query(5, ge=1, le=20, description="Top-K results"),
    project: Optional[str] = Query(None, description="Optional filter: Project exact match"),
    status: Optional[str]  = Query(None, description="Optional filter: Status exact match"),
):
    """
    Semantic search over embedded tasks.
    Optional filters: project, status (exact matches on metadata).
    """
    try:
        query_emb = model.encode([q])
        chroma_filter = {}
        if project: chroma_filter["Project"] = project
        if status:  chroma_filter["Status"]  = status

        res = collection.query(
            query_embeddings=query_emb,
            n_results=k,
            where=chroma_filter if chroma_filter else None,
        )

        # normalize response for readability
        out = []
        ids = res.get("ids", [[]])[0]
        docs= res.get("documents", [[]])[0]
        metas=res.get("metadatas", [[]])[0]
        dists=res.get("distances", [[]])[0] if "distances" in res else [None]*len(ids)

        for i in range(len(ids)):
            m = metas[i] if i < len(metas) else {}
            out.append({
                "id": ids[i],
                "distance": dists[i],
                "project": m.get("Project"),
                "status": m.get("Status"),
                "priority": m.get("Priority"),
                "subject": m.get("Subject"),
                "assignee": m.get("Assignee"),
                "created": m.get("Created"),
                "updated": m.get("Updated"),
                "tags": m.get("Tags"),
                "preview": docs[i][:300] if i < len(docs) else "",
            })

        return {"query": q, "k": k, "filters": chroma_filter, "results": out}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


#  Health check endpoint
@app.get("/health")
def health():
    try:
        peek = collection.peek(limit=1)
        return {
            "ok": True,
            "collection": COLLECTION_NAME,
            "persist_path": str(PROJECT_ROOT / CHROMA_DIR),
            "peeked": len(peek["ids"]) if isinstance(peek, dict) and "ids" in peek else 0,
            "model": EMBED_MODEL,
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}