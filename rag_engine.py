# rag_engine.py
# RAG system — no FAISS, no OpenMP conflicts.
# Uses only:
# - google-generativeai  (already in your project)
# - numpy                (already installed)
# - langchain            (text splitting only)
# Why no FAISS:
# FAISS ships Intel's libiomp5md.dll which conflicts with
# PyTorch's libomp140.x86_64.dll on Windows, crashing
# Streamlit immediately. Pure-NumPy cosine similarity is
# fast enough for the chunk counts this app produces
# (typically < 500 chunks) and has zero native dependencies.
# Embedding batching:
# Instead of one API call per chunk, chunks are sent in
# batches of BATCH_SIZE using batchEmbedContents, which is
# ~10x faster for large documents.
# How it works:
# 1. Split context into 800-char overlapping chunks
# 2. Embed chunks via Gemini gemini-embedding-001 (batched)
# 3. Store as plain NumPy matrix (rows = chunks)
# 4. On each question: embed question → cosine similarity
# → pick top-K chunks
# 5. Send ONLY those chunks to Gemini for answering

import json
import re

import numpy as np
import google.generativeai as genai
from langchain.text_splitter import RecursiveCharacterTextSplitter

EMBEDDING_MODEL = "models/gemini-embedding-001"
BATCH_SIZE = 20   # batchEmbedContents accepts up to 100; 20 is safe & fast

# INTERNAL — embed texts via Gemini (batched)
def _embed_texts(texts: list[str], api_key: str) -> np.ndarray:
    """
    Embed a list of strings using Gemini gemini-embedding-001.
    Sends requests in batches to avoid per-chunk API overhead.
    Returns float32 numpy array of shape (len(texts), embedding_dim).
    """
    genai.configure(api_key=api_key)
    all_vectors = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        result = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=batch,                    # list → batchEmbedContents
            task_type="retrieval_document",
        )
        # result["embedding"] is a list of vectors when input is a list
        embeddings = result["embedding"]
        if isinstance(embeddings[0], float):
            # Single item returned as flat list — shouldn't happen with list input
            # but guard anyway
            all_vectors.append(embeddings)
        else:
            all_vectors.extend(embeddings)

    return np.array(all_vectors, dtype=np.float32)

def _embed_query(question: str, api_key: str) -> np.ndarray:
    """
    Embed a single query string.
    Returns normalised float32 array of shape (embedding_dim,).
    """
    genai.configure(api_key=api_key)
    result = genai.embed_content(
        model=EMBEDDING_MODEL,
        content=question,
        task_type="retrieval_query",
    )
    vec = np.array(result["embedding"], dtype=np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec

# RAG INDEX  — plain dataclass, no native dependencies
class RagIndex:
    """
    Holds chunk texts and their L2-normalised embedding matrix.
    Similarity search is pure NumPy — no FAISS, no OpenMP.
    """
    def __init__(self, vectors: np.ndarray, chunks: list[str]):
        # Pre-normalise so dot-product == cosine similarity at query time
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self.vectors: np.ndarray = vectors / norms   # shape (N, dim)
        self.chunks: list[str]   = chunks

# BUILD INDEX
def build_rag_index(context: str, api_key: str) -> RagIndex:
    """
    Split context → embed chunks (batched) → build NumPy index.
    Call once after Analyse and store in session_state["rag_index"].
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(context)

    if not chunks:
        raise ValueError("No text chunks could be created from the context.")

    vectors = _embed_texts(chunks, api_key)
    return RagIndex(vectors=vectors, chunks=chunks)

# RETRIEVE RELEVANT CHUNKS
def retrieve_relevant_chunks(rag: RagIndex, question: str, api_key: str, k: int = 5) -> str:
    """
    Embed the question, compute cosine similarity against all chunks,
    return top-k most relevant chunks joined as a single string.
    """
    q_vec = _embed_query(question, api_key)          # shape (dim,)
    scores = rag.vectors @ q_vec                     # shape (N,) — cosine sims
    k = min(k, len(rag.chunks))
    top_indices = np.argsort(scores)[::-1][:k]       # descending
    retrieved = [rag.chunks[i] for i in top_indices]
    return "\n\n---\n\n".join(retrieved)

# PROMPT BUILDER
def _build_rag_prompt(retrieved_context: str, question: str, history: str = "") -> str:
    system_prompt = (
        "You are a rigorous and highly capable research assistant. "
        "Your responses must be precise, evidence-based, and grounded strictly "
        "in the provided context chunks. These chunks were selected as the most "
        "relevant parts of the research material for this specific question. "
        "Where the context is insufficient, state that clearly. "
        "Maintain a formal, academic tone. Structure your answer with clear reasoning."
    )
    related_instructions = (
        "\n\nAfter your answer, append a JSON block with relevant references. "
        "Include any article, paper, website, or resource relevant to the question. "
        "The only hard rule: do NOT fabricate URLs. Only include URLs you are confident exist. "
        "When in doubt, use the homepage (e.g. https://en.wikipedia.org/wiki/Topic). "
        "Aim for 2-5 references. Only output an empty array if no public resource exists.\n\n"
        "Format exactly:\n"
        "<<<RELATED_ARTICLES\n"
        "[\n"
        '  {"title": "Full article title", "url": "https://...", "reason": "One sentence why relevant"},\n'
        '  ...\n'
        "]\n"
        "RELATED_ARTICLES>>>"
    )
    history_block = (
        f"\n\nCONVERSATION HISTORY:\n{history.strip()}" if history.strip() else ""
    )
    return (
        f"SYSTEM:\n{system_prompt}\n\n"
        f"RETRIEVED CONTEXT CHUNKS (most relevant to your question):\n"
        f"{retrieved_context.strip()}"
        f"{history_block}\n\n"
        f"USER QUESTION:\n{question.strip()}\n\n"
        f"ASSISTANT:\nAnswer:{related_instructions}"
    )

# RESPONSE PARSER
def _parse_response(raw: str) -> tuple:
    pattern = r"<<<RELATED_ARTICLES\s*(.*?)\s*RELATED_ARTICLES>>>"
    match = re.search(pattern, raw, re.DOTALL)
    if not match:
        return raw.strip(), []
    answer = raw[:match.start()].strip()
    json_str = match.group(1).strip()
    try:
        articles = json.loads(json_str)
        if not isinstance(articles, list):
            articles = []
        valid = [
            a for a in articles
            if isinstance(a, dict)
            and a.get("title", "").strip()
            and a.get("url", "").strip().startswith("http")
            and a.get("reason", "").strip()
        ]
        return answer, valid
    except (json.JSONDecodeError, ValueError):
        return answer, []

# MAIN RAG CHAT FUNCTION
def generate_rag_response(
    rag: RagIndex,
    question: str,
    api_key: str,
    history: str = "",
    k: int = 5,
) -> tuple:
    """
    Full RAG pipeline for one chat turn.
      1. Embed question + retrieve top-k chunks (NumPy cosine similarity)
      2. Build focused prompt with only those chunks
      3. Call Gemini — small payload, fast response
      4. Parse and return (answer, related_articles)
    """
    retrieved = retrieve_relevant_chunks(rag, question, api_key, k=k)
    prompt = _build_rag_prompt(retrieved, question, history)

    genai.configure(api_key=api_key)
    gen_config = {
        "temperature": 0.4,
        "top_p": 1,
        "top_k": 32,
        "max_output_tokens": 4096,
    }
    model = genai.GenerativeModel("models/gemini-2.5-flash-lite", generation_config=gen_config)
    raw = model.generate_content(prompt).text.strip()
    return _parse_response(raw)

# INDEX BUILD HELPER
def get_or_build_index(context: str, api_key: str) -> RagIndex:
    """Build and return a RagIndex."""
    return build_rag_index(context, api_key)