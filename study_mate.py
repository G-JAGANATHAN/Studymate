# study_mate.py
"""
StudyMate - single-file Streamlit app
Features:
- Upload one or more PDFs
- Extract text with PyMuPDF
- Chunk text (500 words, 100 overlap)
- Create embeddings with sentence-transformers (all-MiniLM-L6-v2)
- Index with FAISS (cosine similarity via IndexFlatIP + normalized vectors)
- Query: retrieve top-k chunks, show chunks, optionally call IBM Watsonx or a local/generic LLM
- Session Q&A history + download
"""

import os
import time
import streamlit as st
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import json
from typing import List, Tuple
from dotenv import load_dotenv

# Optional: IBM Watsonx import placeholder (uncomment if you install the SDK)
# from ibm_watsonx_ai import ApiClient, SomeModelCall  # placeholder - verify SDK names

load_dotenv()

# -------------------------------
# Config
# -------------------------------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE_WORDS = 500
CHUNK_OVERLAP = 100
TOP_K = 3  # retrieved chunks

# -------------------------------
# Utilities
# -------------------------------
def extract_text_from_pdf(file_bytes) -> str:
    """Use PyMuPDF to extract text from a bytes-like PDF file."""
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    texts = []
    for page in doc:
        texts.append(page.get_text("text"))
    doc.close()
    return "\n\n".join(texts)

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE_WORDS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Chunk text by words with overlap."""
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i:i+chunk_size]
        chunks.append(" ".join(chunk_words))
        i += chunk_size - overlap
    return chunks

# -------------------------------
# Embedding + Index
# -------------------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(EMBED_MODEL_NAME)

def build_embeddings(model: SentenceTransformer, texts: List[str]) -> np.ndarray:
    embs = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    # normalize for cosine similarity when using IndexFlatIP
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-10
    embs = embs / norms
    return embs.astype("float32")

def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(embeddings)
    return index

# -------------------------------
# Retrieval
# -------------------------------
def retrieve(query: str, model: SentenceTransformer, index: faiss.IndexFlatIP, texts: List[str], embeddings: np.ndarray, top_k: int = TOP_K) -> List[Tuple[int, float, str]]:
    q_emb = model.encode([query], convert_to_numpy=True)
    q_emb = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-10)
    q_emb = q_emb.astype("float32")
    scores, ids = index.search(q_emb, top_k)
    results = []
    for idx, score in zip(ids[0], scores[0]):
        if idx < 0 or idx >= len(texts):
            continue
        results.append((int(idx), float(score), texts[int(idx)]))
    return results

# -------------------------------
# Optional: LLM call (IBM Watsonx placeholder)
# -------------------------------
def call_ibm_watsonx(system_prompt: str, context_chunks: List[str], user_question: str) -> str:
    """
    Placeholder function for IBM Watsonx call.
    Replace with actual ibm-watsonx-ai SDK usage as required.
    The StudyMate PDF referenced uses Watsonx Mixtral in examples.
    Keep the prompt short and include context chunks.
    """
    # Example pseudo-code (you must replace with the real SDK usage and env vars):
    # api_key = os.getenv("IBM_API_KEY")
    # url = os.getenv("IBM_URL")
    # model_id = os.getenv("IBM_MODEL_ID","mistralai/mixtral-8x7b-instruct-v01")
    # client = ApiClient(api_key=api_key, url=url)
    # prompt = system_prompt + "\n\n" + "\n\n".join(context_chunks) + "\n\nQ: " + user_question
    # response = client.generate(model=model_id, prompt=prompt, max_tokens=300, temperature=0.2)
    # return response.text
    #
    # For now, return an extractive join of the chunks as fallback:
    return " ".join(context_chunks)

# -------------------------------
# Streamlit App
# -------------------------------
st.set_page_config(page_title="StudyMate", layout="wide")
st.title("StudyMate — PDF Q&A (local RAG demo)")

# Sidebar: config
with st.sidebar.expander("Settings", expanded=False):
    st.write("Chunk size (words)")
    cs = st.number_input("chunk_size", min_value=100, max_value=2000, value=CHUNK_SIZE_WORDS, step=50)
    ov = st.number_input("overlap", min_value=0, max_value=cs-1, value=CHUNK_OVERLAP, step=10)
    k = st.number_input("Top-k retrieval", min_value=1, max_value=10, value=TOP_K, step=1)
    use_ibm = st.checkbox("Use IBM Watsonx for answer generation (set env vars)", value=False)

# File uploader
uploaded_files = st.file_uploader("Upload PDF(s)", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    all_chunks = []
    metadata = []  # list of (filename, chunk_id, start_word_index)
    for f in uploaded_files:
        raw = f.read()
        text = extract_text_from_pdf(raw)
        chunks = chunk_text(text, chunk_size=int(cs), overlap=int(ov))
        for i, ch in enumerate(chunks):
            all_chunks.append(ch)
            metadata.append({"filename": f.name, "chunk_id": i})
    if len(all_chunks) == 0:
        st.error("No text extracted from the PDF(s).")
        st.stop()

    # Load embedding model
    with st.spinner("Loading embedding model..."):
        embed_model = load_embedding_model()

    # Build embeddings and index (cache by number of chunks and names)
    embeddings = build_embeddings(embed_model, all_chunks)
    index = build_faiss_index(embeddings)

    st.success(f"Processed {len(all_chunks)} chunks from {len(uploaded_files)} file(s).")

    # Query input
    st.markdown("---")
    st.header("Ask a question about the uploaded PDFs")
    question = st.text_input("Your question", value="")
    ask_btn = st.button("Ask")

    # Session history in st.session_state
    if "qa_history" not in st.session_state:
        st.session_state["qa_history"] = []

    if ask_btn and question.strip():
        with st.spinner("Retrieving relevant passages..."):
            results = retrieve(question, embed_model, index, all_chunks, embeddings, top_k=int(k))

        # Prepare context for LLM (top-k texts)
        top_texts = [r[2] for r in results]
        # Optionally call IBM Watsonx (placeholder)
        if use_ibm:
            system_prompt = "Answer strictly from the context. Do not hallucinate. Provide references."
            answer = call_ibm_watsonx(system_prompt, top_texts, question)
        else:
            # Simple extractive answer: join top chunks and append short summary
            answer = "\n\n".join([f"(source score={r[1]:.3f})\n{r[2]}" for r in results])

        # Save history
        st.session_state.qa_history.insert(0, {"q": question, "a": answer, "time": time.ctime(), "sources": results})

    # Show history and download button
    st.markdown("### Q&A History")
    for i, item in enumerate(st.session_state.qa_history):
        with st.expander(f"Q: {item['q']} — {item['time']}"):
            st.markdown("**Answer:**")
            st.write(item["a"])
            st.markdown("**Referenced chunks:**")
            for idx, score, txt in item["sources"]:
                meta = metadata[idx] if idx < len(metadata) else {}
                st.write(f"- file: {meta.get('filename','unknown')} (chunk {meta.get('chunk_id','?')}) — score {score:.4f}")
                st.write(txt[:800] + ("..." if len(txt) > 800 else ""))

    if st.session_state.qa_history:
        if st.button("Download Q&A history"):
            txt = ""
            for item in reversed(st.session_state.qa_history):
                txt += f"Time: {item['time']}\nQ: {item['q']}\nA: {item['a']}\n---\n"
            st.download_button("Download .txt", data=txt, file_name="study_mate_history.txt", mime="text/plain")
else:
    st.info("Upload one or more PDFs to start. This demo runs locally (no cloud required).")
