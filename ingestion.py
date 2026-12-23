"""
ingestion.py
------------
Loads raw documents (plain text or PDF) into LangChain Document objects,
ready for chunking and indexing. This is the first stage of the modular
pipeline: indexing -> retrieval -> generation.
"""

import os
import glob
from langchain_core.documents import Document


def load_text_documents(folder_path: str) -> list[Document]:
    """Loads every .txt file in folder_path as a LangChain Document."""
    docs = []
    for filepath in sorted(glob.glob(os.path.join(folder_path, "*.txt"))):
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        docs.append(
            Document(page_content=text, metadata={"source": os.path.basename(filepath)})
        )
    return docs


def load_pdf_documents(folder_path: str) -> list[Document]:
    """Loads every .pdf file in folder_path using LangChain's PyPDFLoader."""
    from langchain_community.document_loaders import PyPDFLoader

    docs = []
    for filepath in sorted(glob.glob(os.path.join(folder_path, "*.pdf"))):
        loader = PyPDFLoader(filepath)
        docs.extend(loader.load())
    return docs


def load_documents(folder_path: str) -> list[Document]:
    """Loads both .txt and .pdf documents from a folder."""
    return load_text_documents(folder_path) + load_pdf_documents(folder_path)
