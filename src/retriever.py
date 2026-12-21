"""
src/retriever.py — Hybrid QASPER corpus loader, chunker, and BM25 + Dense + RRF retriever.

Loads curated QASPER research papers from data/qasper_papers.json, splits them
into section-aware chunks tagged with [paper_id | section], and supports three
retrieval modes:
  - "dense"  : Chroma vector store (OpenAI text-embedding-3-large by default, or
               local SentenceTransformer when EMBEDDING_PROVIDER=huggingface)
  - "bm25"   : Sparse lexical retrieval via rank_bm25.BM25Okapi
  - "hybrid" : Reciprocal Rank Fusion (RRF) combining BM25 + Dense rankings

Run standalone:
    python -m src.retriever
"""

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable
from rank_bm25 import BM25Okapi

load_dotenv()
print("HF_TOKEN loaded:", bool(os.getenv("HF_TOKEN")))

DATA_PATH = Path("data/qasper_papers.json")
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 300
DEFAULT_OPENAI_EMBEDDING = "text-embedding-3-large"
DEFAULT_HF_EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_NVIDIA_EMBEDDING = "nvidia/nemotron-3.5-embed-8b"
DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"


def default_db_dir() -> Path:
    if os.getenv("CHROMA_DIR"):
        return Path(os.getenv("CHROMA_DIR"))
    provider = os.getenv("EMBEDDING_PROVIDER", "openai").strip().lower()
    if provider == "huggingface":
        return Path("chroma_store_hf")
    if provider == "nvidia":
        return Path("chroma_store_nvidia")
    return Path("chroma_store")


DB_DIR = default_db_dir()


class LocalSentenceTransformerEmbeddings:
    """Minimal LangChain-compatible embedding wrapper around SentenceTransformer."""

    def __init__(self, model_name: str = DEFAULT_HF_EMBEDDING):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode([text], normalize_embeddings=True)[0]
        return vector.tolist()


def get_embeddings():
    """Return configured embedding model ('openai', 'nvidia' NIM, or 'huggingface')."""
    provider = os.getenv("EMBEDDING_PROVIDER", "openai").strip().lower()
    if provider == "huggingface":
        model_name = os.getenv("HF_EMBEDDING_MODEL", DEFAULT_HF_EMBEDDING)
        return LocalSentenceTransformerEmbeddings(model_name=model_name)

    if provider == "nvidia":
        from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

        model_name = os.getenv("NVIDIA_EMBEDDING_MODEL", DEFAULT_NVIDIA_EMBEDDING)
        api_key = os.getenv("NVIDIA_API_KEY") or os.getenv("OPENAI_API_KEY")
        kwargs = {
            "model": model_name,
            "api_key": api_key,
            "truncate": "END",
            "max_batch_size": 16  # avoids errors if a chunk exceeds the model's context length
        }
        # Only pass base_url if you're using a self-hosted NIM or custom endpoint
        if os.getenv("NVIDIA_BASE_URL"):
            kwargs["base_url"] = os.getenv("NVIDIA_BASE_URL")
        return NVIDIAEmbeddings(**kwargs)

    from langchain_openai import OpenAIEmbeddings

    model_name = os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_OPENAI_EMBEDDING)
    return OpenAIEmbeddings(model=model_name, timeout=45, max_retries=4)


def load_papers(data_path: str | Path = DATA_PATH) -> list[dict]:
    """Load curated QASPER papers from JSON."""
    with open(data_path, encoding="utf-8") as f:
        return json.load(f)


def build_chunks(
    data_path: str | Path = DATA_PATH,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Convert QASPER papers into section-aware chunks with citation headers."""
    papers = load_papers(data_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks: list[Document] = []
    for paper in papers:
        paper_id = paper["paper_id"]
        title = paper["title"]

        sections = []
        if paper.get("abstract"):
            sections.append({"section_name": "Abstract", "paragraphs": [paper["abstract"]]})
        sections.extend(paper.get("sections", []))

        for sec in sections:
            section_name = sec.get("section_name") or "Body"
            paragraphs = [p.strip() for p in sec.get("paragraphs", []) if p and p.strip()]
            if not paragraphs:
                continue

            sec_text = "\n\n".join(paragraphs)
            split_texts = splitter.split_text(sec_text)
            for idx, piece in enumerate(split_texts):
                header = f"[{paper_id} | {section_name}] {title}"
                chunks.append(
                    Document(
                        page_content=f"{header}\n{piece}",
                        metadata={
                            "paper_id": paper_id,
                            "title": title,
                            "section": section_name,
                            "chunk_index": idx,
                            "chunk_id": f"{paper_id}::{section_name}::{idx}",
                        },
                    )
                )
    return chunks


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    rrf_k: int = 60,
    top_n: int = 10,
) -> list[Document]:
    """Fuse multiple ranked Document lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    by_id: dict[str, Document] = {}

    for docs in ranked_lists:
        for rank, doc in enumerate(docs, start=1):
            doc_id = doc.metadata.get("chunk_id") or doc.page_content[:120]
            by_id[doc_id] = doc
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

    sorted_ids = sorted(scores, key=lambda did: scores[did], reverse=True)
    return [by_id[did] for did in sorted_ids[:top_n]]


def load_store(
    data_path: str | Path = DATA_PATH,
    db_dir: str | Path | None = None,
):
    """Load persisted Chroma store or build it once from QASPER chunks."""
    from langchain_chroma import Chroma

    embeddings = get_embeddings()
    db_path = Path(db_dir) if db_dir is not None else default_db_dir()
    if db_path.exists() and any(db_path.iterdir()):
        return Chroma(persist_directory=str(db_path), embedding_function=embeddings)

    chunks = build_chunks(data_path=data_path)
    ids = [f"chunk_{i:05d}" for i in range(len(chunks))]
    return Chroma.from_documents(
        chunks,
        embeddings,
        ids=ids,
        persist_directory=str(db_path),
    )


class BM25Index:
    """In-memory BM25 sparse retriever over the exact same QASPER chunks."""

    def __init__(self, chunks: list[Document]):
        self.chunks = chunks
        self._corpus_tokens = [_tokenize(doc.page_content) for doc in chunks]
        self._bm25 = BM25Okapi(self._corpus_tokens)

    def search(self, query: str, k: int = 10) -> list[Document]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return self.chunks[:k]
        scores = self._bm25.get_scores(q_tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.chunks[i] for i in top_indices]


class HybridRetriever:
    """Retriever supporting 'hybrid' (BM25 + Dense + RRF), 'dense', or 'bm25'."""

    def __init__(
        self,
        k: int = 10,
        mode: str = "hybrid",
        rrf_k: int = 60,
        data_path: str | Path = DATA_PATH,
        db_dir: str | Path | None = None,
    ):
        if mode not in {"hybrid", "dense", "bm25"}:
            raise ValueError(f"Unsupported retriever mode: {mode!r}")

        self.k = k
        self.mode = mode
        self.rrf_k = rrf_k
        self.chunks = build_chunks(data_path=data_path)
        self.bm25 = BM25Index(self.chunks) if mode in {"hybrid", "bm25"} else None
        self.store = load_store(data_path=data_path, db_dir=db_dir) if mode in {"hybrid", "dense"} else None

    @traceable(run_type="retriever", name="HybridRetriever")
    def invoke(self, query: str) -> list[Document]:
        if self.mode == "bm25":
            return self.bm25.search(query, k=self.k)
        if self.mode == "dense":
            return self.store.similarity_search(query, k=self.k)

        # Over-fetch per branch moderately so RRF has overlap without extra latency
        branch_k = min(max(self.k + 5, 15), 25)
        bm25_docs = self.bm25.search(query, k=branch_k)
        dense_docs = self.store.similarity_search(query, k=branch_k)
        return reciprocal_rank_fusion([bm25_docs, dense_docs], rrf_k=self.rrf_k, top_n=self.k)


def build_retriever(k: int = 5, mode: str = "hybrid") -> HybridRetriever:
    return HybridRetriever(k=k, mode=mode)


if __name__ == "__main__":
    bm25_only = HybridRetriever(k=5, mode="hybrid")
    results = bm25_only.invoke("In Sentence-BERT, what evaluation metric is used for STS tasks?")
    for r in results:
        print(f"[{r.metadata['paper_id']} | {r.metadata['section']}] {r.page_content[:140]}...\n")
