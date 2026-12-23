"""
vector_store.py
---------------
Embeds document chunks with a Hugging Face sentence-transformer model
and stores them in a local FAISS index for fast semantic (cosine
similarity) search. This is the "retrieval" stage of the pipeline,
kept separate from ingestion and generation so any piece can be
swapped independently (e.g. a different embedding model, or Chroma
instead of FAISS) without touching the rest of the code.
"""

import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# Small (~90MB), fast, and strong enough for short-document semantic search
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},  # required for cosine similarity
    )


def build_vector_store(chunks: list[Document], index_path: str = "faiss_index") -> FAISS:
    embeddings = _get_embeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(index_path)
    return vector_store


def load_vector_store(index_path: str = "faiss_index") -> FAISS:
    embeddings = _get_embeddings()
    return FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)


def get_or_build_vector_store(chunks: list[Document], index_path: str = "faiss_index") -> FAISS:
    """Avoids re-embedding every run — loads the saved index if it exists."""
    if os.path.exists(index_path):
        return load_vector_store(index_path)
    return build_vector_store(chunks, index_path)
