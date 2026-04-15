import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

# ======================
# CONFIG
# ======================
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
PDF_FOLDER = "./pdfs"

GROQ_MODEL = "groq/compound"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DB_PATH = "./chroma_db_test"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
TOP_K = 2

os.environ["GROQ_API_KEY"] = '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'


# ======================
# HELPERS
# ======================
def guess_drug_name(filename):
    return filename.split("_")[0].lower()


def guess_category(text):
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
                "category": category
            })

        documents.extend(pages)

    return documents


# ======================
# SPLIT
# ======================
def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(documents)


# ======================
# VECTOR DB
# ======================
def create_or_load_db(chunks):
    embedding = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    if not Path(CHROMA_DB_PATH).exists():
        return Chroma.from_documents(
            documents=chunks,
            embedding=embedding,
            persist_directory=CHROMA_DB_PATH
        )
    else:
        return Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embedding
        )


# ======================
# LLM
# ======================
def load_llm():
    return ChatGroq(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.1
    )


# ======================
# RAG PIPELINE
# ======================
def rag(query, vector_store, llm):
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
# CHAT LOOP
# ======================
def chat_loop(vector_store, llm):
    while True:
        query = input("You: ")

        if query.lower() == "exit":
            break

        answer = rag(query, vector_store, llm)
        print("Bot:", answer)


# ======================
# MAIN
# ======================
def main():
    docs = load_documents()
    if not docs:
        print("No PDFs found in ./pdfs")
        return

    chunks = split_documents(docs)
    vector_store = create_or_load_db(chunks)
    llm = load_llm()

    chat_loop(vector_store, llm)


if __name__ == "__main__":
    main()