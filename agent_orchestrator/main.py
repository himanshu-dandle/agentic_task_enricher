from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
from dotenv import load_dotenv
from typing import Optional, List
from datetime import datetime
import os
import re
import asyncio
import httpx

# Optional Gemini (used by /enrich)
import google.generativeai as genai

app = FastAPI(title="Orchestrator", version="0.1.0")

# ---------------- Config ----------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

EMBEDDER_URL = os.getenv("EMBEDDER_URL", "http://127.0.0.1:8001")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")  # use flash by default (cheaper/fewer 429s)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
else:
    print("WARNING: GEMINI_API_KEY not set; /enrich and /enrich_and_export will return 501.")

EXPORT_DIR = (PROJECT_ROOT / "exports")
EXPORT_DIR.mkdir(exist_ok=True)

# ---------------- Schemas ----------------
class QueryIn(BaseModel):
    subject: str = Field("", description="Task title")
    description: str = Field("", description="Task description")
    k: int = Field(5, ge=1, le=20)
    project: Optional[str] = None
    status: Optional[str] = None

class EnrichIn(QueryIn):
    suggestions: int = 5  # number of next actions to suggest

# ---------------- Helpers ----------------
def _clean_placeholder(v: Optional[str]) -> Optional[str]:
    if v is None:
        return None
    s = v.strip()
    return None if s == "" or s.lower() in ("string", "null") else s

def _format_context(results: List[dict], max_items: int = 4, max_preview_chars: int = 500) -> str:
    out = []
    for r in results[:max_items]:
        preview = (r.get("preview") or "")[:max_preview_chars].replace("\n", " ")
        subj = (r.get("subject") or "").strip()
        out.append(
            f"- [{r.get('id')}] {subj} | "
            f"status={r.get('status')} | assignee={r.get('assignee')} | tags={r.get('tags')}\n"
            f"  preview: {preview}"
        )
    return "\n".join(out)

def _slug(text: str, maxlen: int = 60) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", (text or "").strip()).strip("-")
    return s[:maxlen] or "task"

# ---------------- Routes ----------------
@app.get("/")
def root():
    return {"message": "Orchestrator running", "embedder_url": EMBEDDER_URL, "model": GEMINI_MODEL}

@app.post("/similar")
async def similar(body: QueryIn):
    q = (body.subject + "\n" + body.description).strip()
    project = _clean_placeholder(body.project)
    status  = _clean_placeholder(body.status)

    params = {"q": q, "k": max(1, min(body.k, 20))}
    if project: params["project"] = project
    if status:  params["status"]  = status

    try:
        for attempt in range(2):
            try:
                async with httpx.AsyncClient(timeout=30) as client:
                    r = await client.get(f"{EMBEDDER_URL}/search", params=params)
                    r.raise_for_status()
                    data = r.json()
                    return {
                        "query_used": q[:400],
                        "k": params["k"],
                        "filters": {"project": project, "status": status},
                        "results": data.get("results", []),
                    }
            except httpx.HTTPError:
                if attempt == 1: raise
                await asyncio.sleep(0.8)
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"Embedder error: {e}")

@app.post("/enrich")
async def enrich(body: EnrichIn):
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=501, detail="GEMINI_API_KEY not configured.")

    # 1) Retrieve similar tasks
    q = (body.subject + "\n" + body.description).strip()
    project = _clean_placeholder(body.project)
    status  = _clean_placeholder(body.status)
    params = {"q": q, "k": min(max(body.k, 1), 8)}  # cap K to keep prompt small
    if project: params["project"] = project
    if status:  params["status"]  = status

    try:
        async with httpx.AsyncClient(timeout=45) as client:
            r = await client.get(f"{EMBEDDER_URL}/search", params=params)
            r.raise_for_status()
            search_data = r.json()
            results = search_data.get("results", [])
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"Embedder error: {e}")

    # 2) Build trimmed context
    context_block = _format_context(results, max_items=4, max_preview_chars=500)
    prompt = f"""
You are a senior engineering lead. Enrich the task so it is implementation-ready.

NEW TASK
Subject: {body.subject}
Description: {body.description}

SIMILAR HISTORICAL TASKS (top {min(len(results),4)})
{context_block}

REQUIREMENTS
- Enriched description (~200–300 words)
- Acceptance criteria (3–5 bullets)
- Assumptions & dependencies (bullets)
- {min(max(body.suggestions,1),6)} concrete next actions (bullets)
- Base suggestions only on the new task + context
- Refer to historical tasks by their [id] if relevant

Return Markdown with sections:
## Enriched Description
## Acceptance Criteria
## Assumptions & Dependencies
## Next Actions
""".strip()

    # 3) Call Gemini with caps + retry on 429
    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        generation_config = {"temperature": 0.4, "max_output_tokens": 700}

        backoffs = [0, 15, 30, 60]  # seconds
        last_err = None
        for delay in backoffs:
            if delay:
                await asyncio.sleep(delay)
            try:
                resp = model.generate_content(prompt, generation_config=generation_config)
                text = resp.text if hasattr(resp, "text") else str(resp)
                return {
                    "query_used": q[:400],
                    "k": params["k"],
                    "results_used": min(len(results),4),
                    "model": GEMINI_MODEL,
                    "markdown": text,
                }
            except Exception as e:
                last_err = e
                if "429" not in str(e):
                    break
        raise last_err
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini error: {e}")

@app.post("/enrich_and_export")
async def enrich_and_export(body: EnrichIn):
    """Runs /enrich and saves the markdown to exports/<timestamp>-<slug>.md"""
    enriched = await enrich(body)  # may raise 501/502/500 as above

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = _slug(body.subject or "task")
    fname = f"{ts}-{slug}.md"
    fpath = EXPORT_DIR / fname

    content = f"""# {body.subject or 'Untitled Task'}

## Original
{body.description or ''}

---

{enriched['markdown']}
"""
    fpath.write_text(content, encoding="utf-8")

    return {
        "saved": True,
        "file": str(fpath),
        "model": enriched.get("model"),
        "results_used": enriched.get("results_used"),
    }

@app.get("/health")
def health():
    return {
        "ok": True,
        "embedder_url": EMBEDDER_URL,
        "model": GEMINI_MODEL,
        "exports_dir": str(EXPORT_DIR),
    }
