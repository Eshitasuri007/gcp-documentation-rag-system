# GCP  Documentation RAG System (Local Prototype)

This project implements a Retrieval-Augmented Generation (RAG) system over Google Cloud documentation.  
It allows users to ask natural-language questions and receive grounded answers supported by retrieved document sources.

The system is built as a local prototype, with a design that cleanly maps to a production deployment on Google Cloud Platform.

---

## Architecture

PDF Documents  
→ Chunking  
→ Embeddings  
→ Vector Store  

User Question  
→ Semantic Retrieval  
→ Context Construction  
→ Prompted LLM Generation  
→ Answer + Source References

---

## Project Structure

```text
.
├── rag_core.py      # Core RAG logic (ingestion, retrieval, generation)
├── app.py           # Streamlit UI for interacting with the RAG system
├── data/
│   └── pdfs/        # Input PDF documents
├── chroma_db/       # Persisted vector database
└── README.md
