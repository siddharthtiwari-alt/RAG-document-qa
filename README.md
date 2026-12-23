# Document Question Answering System (RAG)

A Retrieval-Augmented Generation pipeline that answers questions using
context retrieved from your own documents, instead of relying only on
what a language model memorized during training.

## Architecture

The pipeline is split into independent, swappable stages:

```
sample_docs/*.txt,*.pdf
        |
        v
ingestion.py     -- loads raw files into LangChain Documents
        |
        v
chunking.py      -- splits into overlapping chunks (RecursiveCharacterTextSplitter)
        |
        v
vector_store.py  -- embeds chunks (HuggingFace all-MiniLM-L6-v2) into a FAISS index
        |
        v
qa_chain.py      -- retrieves top-k chunks + generates an answer (flan-t5-base)
        |
        v
main.py          -- interactive CLI wiring it all together
evaluation.py    -- Recall@k sanity check for retrieval quality
```

Each stage only depends on the interface of the one before it (a list
of `Document` objects, then a `FAISS` vector store), so any piece —
embedding model, vector database, or generation model — can be swapped
without touching the rest.

## Why these choices

- **Chunking**: 500 characters with 75 overlap balances retrieval
  precision against losing context at chunk boundaries.
- **all-MiniLM-L6-v2** embeddings: small and fast, a common default for
  semantic search on short-to-medium documents.
- **flan-t5-base** for generation: a small, CPU-friendly text2text model
  — good enough to demonstrate the pipeline without needing a GPU or a
  paid API key. Swap in a larger instruction-tuned model for better
  answer quality if you have the compute.
- **Strict prompt template**: explicitly tells the model to say when it
  doesn't know, rather than guessing — the main lever for reducing
  hallucination at this model size.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

First run downloads the embedding model (~90MB) and flan-t5-base
(~250MB) from Hugging Face — cached locally afterward.

## Evaluate retrieval quality

```bash
python evaluation.py
```

Prints Recall@3 across a small labeled question set — rerun this after
changing chunk size, overlap, or the embedding model to see whether
retrieval got better or worse.

## Known limitations / next steps

- flan-t5-base is small; answers on nuanced questions can be shallow.
  Swapping in a 7B+ instruct model (e.g. via `HuggingFaceEndpoint` or
  Ollama) noticeably improves quality.
- No re-ranking step — retrieval is pure cosine similarity. Adding a
  cross-encoder re-ranker on top of the FAISS results would improve
  precision on harder queries.
- Single FAISS index, rebuilt from scratch each time a config changes.
  For a larger corpus, incremental indexing would avoid full re-embeds.
