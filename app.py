
import streamlit as st
import os
import sys
sys.path.append("src")

from extraction import extract_text
from chunking import chunk_text
from embeddings import generate_embeddings, model as embed_model
from vectorstore import build_faiss_index, search_index
from llm import generate_answer

st.set_page_config(page_title="InsightAI", page_icon="📊", layout="wide")

# ---------- Session state setup (keeps data across interactions) ----------
if "all_chunks" not in st.session_state:
    st.session_state.all_chunks = []
if "index" not in st.session_state:
    st.session_state.index = None
if "documents" not in st.session_state:
    st.session_state.documents = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------- Sidebar ----------
with st.sidebar:
    st.title("📊 InsightAI")
    st.caption("Enterprise Document Intelligence")
    st.divider()

    st.subheader("📂 Documents")
    if st.session_state.documents:
        for doc in st.session_state.documents:
            st.markdown(f"✔ {doc}")
    else:
        st.caption("No documents uploaded yet")

    st.divider()
    st.subheader("📈 Statistics")
    st.metric("Documents", len(st.session_state.documents))
    st.metric("Chunks", len(st.session_state.all_chunks))
    st.metric("Questions Asked", len(st.session_state.chat_history))

# ---------- Main area ----------
st.header("InsightAI — Ask Your Documents")

uploaded_files = st.file_uploader(
    "Upload PDF, DOCX, or CSV documents", type=["pdf", "docx", "csv"], accept_multiple_files=True
)
if uploaded_files:
    new_files = [f for f in uploaded_files if f.name not in st.session_state.documents]

    if new_files:
        progress = st.progress(0, text="Starting...")
        for i, file in enumerate(new_files):
            progress.progress((i) / len(new_files), text=f"Reading {file.name}...")

            temp_path = f"data/uploads/{file.name}"
            os.makedirs("data/uploads", exist_ok=True)
            with open(temp_path, "wb") as f:
                f.write(file.getbuffer())

            pages = extract_text(temp_path, file.name)

            progress.progress((i + 0.4) / len(new_files), text=f"Chunking {file.name}...")
            chunks = chunk_text(pages)

            progress.progress((i + 0.7) / len(new_files), text=f"Generating embeddings for {file.name}...")
            chunks = generate_embeddings(chunks)

            st.session_state.all_chunks.extend(chunks)
            st.session_state.documents.append(file.name)

        progress.progress(1.0, text="Building search index...")
        st.session_state.index = build_faiss_index(st.session_state.all_chunks)
        progress.empty()
        st.success(f"Processed {len(new_files)} document(s) successfully!")

st.divider()

# ---------- Chat Interface ----------
st.subheader("💬 Ask InsightAI")

if st.session_state.index is None:
    st.info("Upload at least one document to start asking questions.")
else:
    question = st.text_input("Type your question here...")

    if st.button("Ask") and question.strip():
        with st.spinner("Searching knowledge base and generating answer..."):
            results = search_index(
                question, embed_model, st.session_state.index,
                st.session_state.all_chunks, top_k=3
            )
            answer = generate_answer(question, results)

        st.session_state.chat_history.append({
            "question": question,
            "answer": answer,
            "sources": results
        })

    # Display chat history (most recent first)
    for entry in reversed(st.session_state.chat_history):
        st.markdown(f"**🧑 You:** {entry['question']}")
        st.markdown(f"**🤖 InsightAI:** {entry['answer']}")
        with st.expander("📌 Sources"):
            for chunk in entry["sources"]:
                st.caption(f"{chunk['doc_name']} — Page {chunk['page_number']}")
        st.divider()