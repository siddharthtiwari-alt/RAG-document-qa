"""
qa_chain.py
-----------
Wires retrieval (FAISS) and generation (a local Hugging Face model)
into a RetrievalQA chain.

Generation calls the model directly via AutoModelForSeq2SeqLM +
.generate() instead of going through transformers.pipeline(task=...).
HuggingFace's pipeline() task-name registry has been reorganized across
recent major versions (e.g. "text2text-generation" was folded away in
newer transformers releases), so relying on that string is fragile.
The lower-level model.generate() API is far more stable, so a small
custom LangChain LLM wrapper around it avoids depending on whichever
task-name happens to be valid in the currently-installed version.

The prompt template is deliberately strict — it instructs the model to
answer only from the retrieved context and to say so explicitly when
it can't — which is the main lever available for reducing hallucination
in a small, locally-run model.
"""

from typing import Any, List, Optional

import torch
from pydantic import PrivateAttr
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from langchain_core.language_models.llms import LLM
from langchain_core.prompts import PromptTemplate

# As of LangChain 1.0, RetrievalQA lives in the companion "langchain_classic"
# package (legacy chains were split out of the core "langchain" package).
# It's installed automatically as a dependency of langchain>=1.0.
from langchain_classic.chains import RetrievalQA

GENERATION_MODEL = "google/flan-t5-base"

PROMPT_TEMPLATE = """Use only the context below to answer the question.
If the answer isn't contained in the context, say
"I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:"""


class FlanT5LLM(LLM):
    """Minimal LangChain LLM wrapper around a local Seq2Seq HF model."""

    model_name: str = GENERATION_MODEL
    max_new_tokens: int = 256

    _tokenizer: Any = PrivateAttr(default=None)
    _model: Any = PrivateAttr(default=None)

    def _ensure_loaded(self) -> None:
        if self._model is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)

    @property
    def _llm_type(self) -> str:
        return "flan-t5-local"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs: Any) -> str:
        self._ensure_loaded()
        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            output_ids = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        return self._tokenizer.decode(output_ids[0], skip_special_tokens=True)


def build_llm() -> FlanT5LLM:
    return FlanT5LLM()


def build_qa_chain(vector_store, k: int = 4) -> RetrievalQA:
    llm = build_llm()
    prompt = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "question"])

    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_store.as_retriever(search_kwargs={"k": k}),
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True,
    )