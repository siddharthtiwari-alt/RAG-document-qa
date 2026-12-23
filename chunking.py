"""
chunking.py
-----------
Splits loaded documents into overlapping chunks sized for embedding and
retrieval.

Chunk size is a real trade-off worth being able to explain: smaller
chunks improve retrieval precision (less irrelevant text per match) but
can lose surrounding context; larger chunks preserve context but dilute
the embedding's relevance signal. 500 chars / 75 overlap is a reasonable
default for short-to-medium articles; long technical documents often
want 800-1000 with more overlap.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 75,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)
