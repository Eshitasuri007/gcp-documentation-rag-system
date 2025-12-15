import subprocess
from pathlib import Path
from typing import List, Dict, Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate


DATA_DIR = Path("data/pdfs")
PERSIST_DIR = Path("chroma_db")
OLLAMA_MODEL = "llama3.2:3b"


PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "You are a helpful expert on Google Cloud and Vertex AI.\n"
        "Answer the question using the context.\n\n"
        "Rules:\n"
        "- Prefer the context.\n"
        "- If context is incomplete, answer best-effort and mention what’s missing.\n"
        "- Answer in 3 bullet points, each a full sentence.\n\n"
        "Context:\n{context}\n\n"
        "Question:\n{question}\n\n"
        "Answer:\n-"
    ),
)


def load_documents(data_dir: Path = DATA_DIR) -> List[Any]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    pdf_files = list(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in: {data_dir}")

    docs = []
    for pdf_path in pdf_files:
        loader = PyPDFLoader(str(pdf_path))
        docs.extend(loader.load())

    return docs


def split_documents(docs: List[Any]) -> List[Any]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)


def build_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def build_or_load_vectorstore(chunks: List[Any], embeddings: HuggingFaceEmbeddings) -> Chroma:
    if PERSIST_DIR.exists() and any(PERSIST_DIR.iterdir()):
        return Chroma(persist_directory=str(PERSIST_DIR), embedding_function=embeddings)

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(PERSIST_DIR),
    )


def call_ollama(prompt: str, model: str = OLLAMA_MODEL) -> str:
    result = subprocess.run(
        ["ollama", "run", model],
        input=prompt.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode("utf-8", errors="ignore"))
    return result.stdout.decode("utf-8", errors="ignore").strip()


def format_context(docs: List[Any], max_chars: int = 2200) -> str:
    parts = []
    total = 0
    for d in docs:
        txt = " ".join(d.page_content.split())
        if len(txt) > 450:
            txt = txt[:450]
        if total + len(txt) > max_chars:
            break

        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "n/a")
        parts.append(f"[{Path(src).name} | page {page}] {txt}")
        total += len(txt)

    return "\n".join(parts)


def answer_question(question: str, vectorstore: Chroma) -> Dict[str, Any]:
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})
    retrieved_docs = retriever.invoke(question)

    context = format_context(retrieved_docs)
    prompt = PROMPT.format(context=context, question=question)

    answer = call_ollama(prompt)

    sources = []
    for d in retrieved_docs[:5]:
        sources.append({
            "file": Path(d.metadata.get("source", "unknown")).name,
            "page": d.metadata.get("page", "n/a"),
            "snippet": " ".join(d.page_content.split())[:220] + "..."
        })

    return {"answer": answer, "sources": sources}
