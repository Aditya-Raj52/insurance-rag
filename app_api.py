import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List
from rag_engine import InsuranceRAG

app = FastAPI(title="Insurance Policy RAG API", version="1.0.0")
rag = InsuranceRAG()

class AskRequest(BaseModel):
    question: str
    top_k: int = 5

class SourceItem(BaseModel):
    source: str
    page: int
    text: str
    similarity: float

class AskResponse(BaseModel):
    answer: str
    sources: List[SourceItem]

@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    os.makedirs("./temp_uploads", exist_ok=True)
    temp_path = os.path.join("./temp_uploads", file.filename)
    
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        chunk_count = rag.ingest_pdf(temp_path)
        return {
            "status": "success",
            "filename": file.filename,
            "chunks_ingested": chunk_count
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
        
    answer, sources = rag.generate_answer(payload.question, top_k=payload.top_k)
    return {
        "answer": answer,
        "sources": sources
    }