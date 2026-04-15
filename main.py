import os
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

# ======================
# CONFIG
# ======================
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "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")
PDF_FOLDER = "./pdfs"
GROQ_MODEL = "compound-beta"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DB_PATH = "./chroma_db_test"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
TOP_K = 2

# ======================
# GLOBAL STATE
# ======================
app_state = {
    "vector_store": None,
    "llm": None,
}

# ======================
# HELPERS
# ======================
def guess_drug_name(filename: str) -> str:
    return filename.split("_")[0].lower()


def guess_category(text: str) -> str:
    text = text.lower()
    if "antibiotic" in text:
        return "antibiotic"
    elif "paracetamol" in text or "pain" in text:
        return "analgesic"
    return "general"


# ======================
# LOAD PDFs
# ======================
def load_documents():
    pdf_folder = Path(PDF_FOLDER)
    pdf_folder.mkdir(exist_ok=True)

    pdf_files = list(pdf_folder.glob("*.pdf"))
    if not pdf_files:
        return []

    documents = []
    for pdf in pdf_files:
        loader = PyPDFLoader(str(pdf))
        pages = loader.load()

        sample_text = " ".join([p.page_content for p in pages[:2]])
        drug = guess_drug_name(pdf.name)
        category = guess_category(sample_text)

        for page in pages:
            page.metadata.update({
                "source": pdf.name,
                "drug_name": drug,
                "category": category,
            })

        documents.extend(pages)

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(documents)


def create_or_load_db(chunks):
    embedding = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    if not Path(CHROMA_DB_PATH).exists():
        return Chroma.from_documents(
            documents=chunks,
            embedding=embedding,
            persist_directory=CHROMA_DB_PATH,
        )
    else:
        return Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embedding,
        )


def load_llm():
    return ChatGroq(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.1,
    )


def rag(query: str, vector_store, llm) -> str:
    docs = vector_store.similarity_search(query, k=TOP_K)

    MAX_CHARS = 1000
    context = ""
    for d in docs:
        chunk = d.page_content[:300]
        if len(context) + len(chunk) > MAX_CHARS:
            break
        context += chunk + "\n\n"

    prompt = f"""
Extract the following from the context:

- Drug Name
- Dosage Instructions
- Composition
- Side Effects

Rules:
- ONLY use the provided context
- If not available, say "Not found"
- DO NOT include reasoning
- RETURN ONLY VALID JSON

Context:
{context}

Question: {query}
"""
    return llm.invoke(prompt).content


# ======================
# LIFESPAN (startup/shutdown)
# ======================
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("Loading documents...")
    docs = load_documents()
    if not docs:
        print("WARNING: No PDFs found in ./pdfs — vector store not initialized.")
        app_state["vector_store"] = None
    else:
        chunks = split_documents(docs)
        app_state["vector_store"] = create_or_load_db(chunks)
        print(f"Loaded {len(docs)} pages, {len(chunks)} chunks.")

    app_state["llm"] = load_llm()
    print("LLM ready.")
    yield
    # Shutdown (nothing to clean up)


# ======================
# APP
# ======================
app = FastAPI(
    title="Drug RAG Chatbot API",
    description="Ask questions about drug information extracted from PDFs.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ======================
# SCHEMAS
# ======================
class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    answer: str


class ReloadResponse(BaseModel):
    message: str
    pages_loaded: int
    chunks_created: int


# ======================
# ROUTES
# ======================
@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "message": "Drug RAG Chatbot API is running."}


@app.get("/health", tags=["Health"])
def health():
    return {
        "status": "ok",
        "vector_store_ready": app_state["vector_store"] is not None,
        "llm_ready": app_state["llm"] is not None,
    }


@app.post("/chat", response_model=QueryResponse, tags=["Chat"])
def chat(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    if app_state["vector_store"] is None:
        raise HTTPException(
            status_code=503,
            detail="Vector store not initialized. Add PDFs to ./pdfs and call /reload.",
        )

    try:
        answer = rag(request.query, app_state["vector_store"], app_state["llm"])
        return QueryResponse(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/reload", response_model=ReloadResponse, tags=["Admin"])
def reload_documents():
    """Re-scan the ./pdfs folder and rebuild the vector store."""
    docs = load_documents()
    if not docs:
        raise HTTPException(status_code=404, detail="No PDFs found in ./pdfs folder.")

    chunks = split_documents(docs)
    app_state["vector_store"] = create_or_load_db(chunks)

    return ReloadResponse(
        message="Vector store reloaded successfully.",
        pages_loaded=len(docs),
        chunks_created=len(chunks),
    )