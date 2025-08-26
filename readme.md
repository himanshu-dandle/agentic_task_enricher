# Agentic AI Task Enricher (Personal Project)

This project implements an **agentic AI task enrichment platform** designed using a **microservices architecture**.  
It retrieves top semantically similar historical tasks using a **vector store (ChromaDB)** and applies **LLM-based RAG** to automatically generate enriched task descriptions, acceptance criteria, assumptions and actionable next steps.

---

## Architecture

```
+------------------+            +--------------------+
|   Streamlit UI   |  ──► API   |    Orchestrator     |
|  (optional)      |           |  (FastAPI + LLM)    |
+------------------+           / \                   |
           |                    |  calls /search     |
           |                    v                    |
           |              +-------------+            |
           |              |  Embedder   |            |
           |              | (FastAPI +  |            |
           └──────────────►  ChromaDB + ST encoder) |
                          +-------------+            |
```

**Services**
| Service       | Function                                                  | Port |
|---------------|-----------------------------------------------------------|------|
| Uploader      | Load and preview CSV data                                 | 8000 |
| Embedder      | Semantic search over tasks (ChromaDB + SentenceTransform) | 8001 |
| Orchestrator  | Retrieves similar tasks + calls LLM for enrichment        | 8002 |

---

## ✅ Run Locally (without Docker)

Activate venv:

```
.\.venv\Scriptsctivate   
```

### 1. Start Embedder (port 8001)
```
python -m uvicorn agent_embedder.main:app --reload --port 8001
```

### 2. Start Orchestrator (port 8002)
```
python -m uvicorn agent_orchestrator.main:app --reload --port 8002
```

### 3. (Optional) Start Uploader (port 8000)
```
python -m uvicorn agent_uploader.main:app --reload --port 8000
```

### 4. (Optional) Start Streamlit UI
```
streamlit run app.py
```

 Test in browser  
- http://127.0.0.1:8001/health   ← embedder  
- http://127.0.0.1:8002/docs     ← orchestrator (API + enrichment)  
- http://127.0.0.1:8000/docs     ← uploader  
- http://127.0.0.1:8501         ← streamlit UI

> **Note**: You must call `/ingest` (on the embedder) once before searching:  
> `POST http://127.0.0.1:8001/ingest?batch_size=128&chunk=1000&clean_full=true`

---

##  Optional Docker Deployment (Compose)

```
docker compose build
docker compose up -d
```

| URL | Description |
|-----|-------------|
| http://localhost:8001/health | Embedder |
| http://localhost:8002/docs   | Orchestrator |

> The embedder service automatically ingests the CSV at startup (via docker-compose command override).

---

##  Tech Stack

- FastAPI (microservices)
- ChromaDB + SentenceTransformers (semantic search)
- Google Gemini (LLM / RAG)
- Docker / Docker Compose (containerization)
- Streamlit (optional UI)

---

## Key Highlights

- ✅ Agentic AI pipeline (retrieval + multi-step LLM reasoning)  
- ✅ Clear microservices architecture (search & reasoning separated)  
- ✅ Docker-ready deployment and local development workflows  
- ✅ RAG-based enrichment of task descriptions for improved documentation  
