import streamlit as st
from rag_core import load_documents, split_documents, build_embeddings, build_or_load_vectorstore, answer_question

st.set_page_config(page_title="GCP RAG Q&A", page_icon="🤖", layout="wide")

st.title("GCP RAG Q&A (Local Ollama)")
st.caption("Ask questions about your Google Cloud PDFs. Answers are grounded with sources.")

# Cache heavy setup so it runs once
# app startup hook
@st.cache_resource
def init_system():
    embeddings = build_embeddings()
    docs = load_documents()
    chunks = split_documents(docs)
    vectorstore = build_or_load_vectorstore(chunks, embeddings)
    return vectorstore, len(docs), len(chunks)

with st.sidebar:
    st.header("System")
    if st.button("Initialize / Reload"):
        st.cache_resource.clear()
        st.rerun()

    vectorstore, num_pages, num_chunks = init_system()
    st.success("Ready")
    st.metric("Pages loaded", num_pages)
    st.metric("Chunks indexed", num_chunks)
    st.write("Model: llama3.2:3b (Ollama)")
    st.write("Embeddings: all-MiniLM-L6-v2")
    st.write("Vector DB: Chroma")

if "chat" not in st.session_state:
    st.session_state.chat = []

question = st.text_input("Your question", placeholder="e.g., How does Vertex AI help build RAG systems?")

col1, col2 = st.columns([1, 1])
ask = col1.button("Ask", type="primary")
clear = col2.button("Clear")

if clear:
    st.session_state.chat = []
    st.rerun()

if ask and question.strip():
    with st.spinner("Thinking..."):
        result = answer_question(question.strip(), vectorstore)
        st.session_state.chat.append({
            "q": question.strip(),
            "a": result["answer"],
            "sources": result["sources"]
        })

st.divider()

for item in reversed(st.session_state.chat):
    st.subheader(f"Q: {item['q']}")
    st.write(item["a"])

    with st.expander("Sources"):
        for i, s in enumerate(item["sources"], 1):
            st.markdown(f"**{i}. {s['file']} (page {s['page']})**")
            st.caption(s["snippet"])

    st.divider()
