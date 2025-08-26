from fastapi import FastAPI, HTTPException
from pathlib import Path
from dotenv import load_dotenv
import os

from utils import detect_columns, load_and_prepare_documents

app = FastAPI(title="Uploader Agent", version="0.1.0")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

# Make sure your .env points to the cleaned/ready file:
# CSV_PATH=data\merged_issues_embedding_ready.csv
CSV_PATH = os.getenv("CSV_PATH", r"data\merged_issues.csv")

@app.get("/")
def root():
    return {
        "message": "Uploader Agent is running!",
        "csv_path": str((PROJECT_ROOT / CSV_PATH).resolve()),
    }

@app.get("/detect_columns")
def detect():
    try:
        csv_full_path = (PROJECT_ROOT / CSV_PATH).resolve()
        return detect_columns(str(csv_full_path))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/load_tasks")
def load_tasks():
    try:
        csv_full_path = (PROJECT_ROOT / CSV_PATH).resolve()
        docs = load_and_prepare_documents(str(csv_full_path))
        return {
            "csv": str(csv_full_path),
            "count": len(docs),
            "preview": docs[:5],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
