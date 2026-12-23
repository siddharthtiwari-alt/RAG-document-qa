"""
main.py
-------
End-to-end pipeline: load + chunk sample_docs/, build (or load) the
FAISS index, then run an interactive question-answering loop.

First run will download the embedding model (~90MB) and the flan-t5-base
generation model (~250MB) from Hugging Face — needs internet the first
time only; both are cached locally after that.
"""

from ingestion import load_documents
from chunking import chunk_documents
from vector_store import get_or_build_vector_store
from qa_chain import build_qa_chain


def main():
    print("Loading and chunking documents...")
    docs = load_documents("sample_docs")
    chunks = chunk_documents(docs)
    print(f"Loaded {len(docs)} document(s) -> {len(chunks)} chunk(s)")

    print("Building vector store...")
    vector_store = get_or_build_vector_store(chunks)

    print("Loading generation model...")
    qa_chain = build_qa_chain(vector_store)

    print("\nReady. Ask a question about the sample docs (or type 'exit'):")
    while True:
        question = input("\n> ")
        if question.strip().lower() in {"exit", "quit"}:
            break
        result = qa_chain.invoke({"query": question})
        print("\nAnswer:", result["result"])
        print("Sources:", [d.metadata.get("source") for d in result["source_documents"]])


if __name__ == "__main__":
    main()
