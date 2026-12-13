import os
import shutil
from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from rag_engine import InsuranceRAG

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_HTML_PATH = os.path.join(BASE_DIR, "static", "index.html")

app = FastAPI(title="Insurance Policy RAG API", version="1.0.0")
rag = InsuranceRAG()


class AskRequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)

class SourceItem(BaseModel):
    source: str
    page: int
    text: str
    similarity: float

class AskResponse(BaseModel):
    answer: str
    sources: List[SourceItem]

@app.get("/", include_in_schema=False)
async def serve_ui():
    if not os.path.exists(INDEX_HTML_PATH):
        raise HTTPException(status_code=404, detail="Frontend UI not found.")
    return FileResponse(INDEX_HTML_PATH)


@app.get("/health")
async def health():
    documents = sorted({r.get("source", "") for r in rag.records if r.get("source")})
    return {
        "status": "ok",
        "chunks_indexed": len(rag.records),
        "documents": documents,
    }


@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    filename = os.path.basename(file.filename or "")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    os.makedirs("./temp_uploads", exist_ok=True)
    temp_path = os.path.join("./temp_uploads", filename)

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        chunk_count = await run_in_threadpool(rag.ingest_pdf, temp_path)
        return {
            "status": "success",
            "filename": filename,
            "chunks_ingested": chunk_count,
            "total_chunks": len(rag.records),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except PermissionError:
                pass

@app.post("/ask", response_model=AskResponse)
async def ask_question(payload: AskRequest):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
        
    answer, sources = await run_in_threadpool(
        rag.generate_answer, payload.question, payload.top_k
    )
    return {
        "answer": answer,
        "sources": sources
    }