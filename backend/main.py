from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag_engine import RAGEngine
import os

app = FastAPI(title="RAG Document Intelligence API")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "your-key-here")
engine = RAGEngine(api_key=GOOGLE_API_KEY)

class QueryRequest(BaseModel):
    question: str
    k: int = 4

@app.get("/health")
def health():
    return {"status": "ok", "docs_loaded": engine.vectorstore is not None}

@app.post("/upload/pdf")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files accepted")
    content = await file.read()
    chunks  = engine.ingest_pdf(content, file.filename)
    return {"message": f"Ingested {file.filename}", "chunks_created": chunks}

@app.post("/upload/text")
async def upload_text(text: str = Form(...), source: str = Form("manual")):
    chunks = engine.ingest_text(text, source)
    return {"message": "Text ingested", "chunks_created": chunks}

@app.post("/query")
def query(req: QueryRequest):
    result = engine.query(req.question, req.k)
    return result

@app.get("/")
def root():
    return {"message": "RAG Platform API — upload docs at /upload/pdf, query at /query"}