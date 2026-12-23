"""
evaluation.py
-------------
A lightweight retrieval-quality check: Recall@k. For a small set of
(question, expected-source) pairs, measures whether the correct source
document shows up among the top-k retrieved chunks.

This isn't a full benchmark — it's a repeatable sanity check you re-run
whenever you change chunk size, overlap, or the embedding model, to see
whether retrieval quality improved or regressed.
"""

from ingestion import load_documents
from chunking import chunk_documents
from vector_store import get_or_build_vector_store

# (question, filename that should be retrieved)
EVAL_SET = [
    ("What hardware do modern AI data centers rely on?", "tech_article.txt"),
    ("How did the goalkeeper affect the outcome of the match?", "sports_article.txt"),
    ("What role does olive oil play in the sauce?", "cooking_article.txt"),
]


def recall_at_k(vector_store, eval_set=EVAL_SET, k: int = 3) -> float:
    hits = 0
    for question, expected_source in eval_set:
        retrieved = vector_store.similarity_search(question, k=k)
        sources = [doc.metadata.get("source") for doc in retrieved]
        is_hit = expected_source in sources
        hits += int(is_hit)
        print(f"Q: {question}\n  expected={expected_source}  retrieved={sources}  hit={is_hit}\n")
    return hits / len(eval_set)


if __name__ == "__main__":
    docs = load_documents("sample_docs")
    chunks = chunk_documents(docs)
    vector_store = get_or_build_vector_store(chunks)
    score = recall_at_k(vector_store)
    print(f"Recall@3: {score:.2f}")
