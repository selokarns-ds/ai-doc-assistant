import os
import glob
import time
import shutil
from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_chroma import Chroma

# 1. Setup
load_dotenv()
app = FastAPI(title="Legal SaaS API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

vector_db = None
llm = None
DATA_FOLDER = "data"
CHROMA_DIR = "./chroma_db"

os.makedirs(DATA_FOLDER, exist_ok=True)


def index_pdf_file(file_path: str) -> int:
    """Loads a PDF, splits into chunks, and stores in local ChromaDB."""
    loader = PyPDFLoader(file_path)
    documents = [doc for doc in loader.load() if doc.page_content.strip()]

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )
    splits = text_splitter.split_documents(documents)

    if not splits:
        return 0

    # Local embeddings: no rate limit, batching of 100 only for SQLite safety
    batch_size = 100
    for i in range(0, len(splits), batch_size):
        vector_db.add_documents(splits[i : i + batch_size])

    return len(splits)


@app.on_event("startup")
def startup_event():
    global vector_db, llm
    print("Loading local embedding model (BAAI/bge-small-en-v1.5) and Gemini LLM...")
    start = time.perf_counter()

    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        vector_db = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings,
        )
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)

        # Auto-index existing PDFs in data/ if fresh DB is empty
        if vector_db._collection.count() == 0:
            pdf_files = glob.glob(os.path.join(DATA_FOLDER, "*.pdf"))
            if pdf_files:
                print(f"Fresh DB detected. Indexing {len(pdf_files)} PDF(s) from '{DATA_FOLDER}'...")
                total_chunks = 0
                for pdf_path in pdf_files:
                    added = index_pdf_file(pdf_path)
                    total_chunks += added
                    print(f"  - Indexed {os.path.basename(pdf_path)} ({added} chunks)")
                print(f"Auto-indexing done: {total_chunks} total chunks.")

        elapsed = time.perf_counter() - start
        print(f"Backend Ready in {elapsed:.2f}s! Total indexed chunks: {vector_db._collection.count()}")
    except Exception as e:
        print(f"Error loading backend: {e}")


class QueryRequest(BaseModel):
    question: str


@app.get("/health")
async def health_check():
    if vector_db is None:
        return {"status": "initializing", "indexed_chunks": 0}
    return {
        "status": "ok",
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "indexed_chunks": vector_db._collection.count(),
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if vector_db is None:
        raise HTTPException(status_code=500, detail="Database is not ready.")

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    file_path = os.path.join(DATA_FOLDER, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    start = time.perf_counter()
    try:
        chunks_added = index_pdf_file(file_path)
        elapsed = time.perf_counter() - start
        return {
            "status": "success",
            "message": f"Document '{file.filename}' processed locally.",
            "chunks_added": chunks_added,
            "processing_time_sec": round(elapsed, 2),
        }
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat")
async def chat_endpoint(request: QueryRequest):
    if vector_db is None:
        raise HTTPException(status_code=500, detail="Database is not ready.")

    try:
        docs = vector_db.similarity_search(request.question, k=6)
        context_text = "\n\n".join([doc.page_content for doc in docs])

        system_prompt = f"""You are an expert Legal Assistant.
Use the 'Legal Context' provided below to accurately answer the user's question.
If the answer is not contained within the context, clearly state: 'I could not find the answer to this in the provided documents.'

Legal Context:
{context_text}

User Question: {request.question}"""

        response = llm.invoke(system_prompt)
        return {"answer": response.content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
