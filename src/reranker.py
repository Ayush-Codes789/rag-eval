"""
src/reranker.py — Cross-encoder reranker on top of HybridRetriever (BM25 + Dense + RRF).

Over-retrieves `fetch_k` candidates using the selected base mode ("hybrid", "dense",
or "bm25"), then optionally scores (query, chunk) pairs together with a CrossEncoder
and keeps the best `top_k` documents.
"""

from functools import lru_cache

from langsmith import traceable
from sentence_transformers import CrossEncoder

from src.retriever import HybridRetriever

# Small, fast, CPU-friendly cross-encoder (~80MB on first download).
CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def get_cross_encoder() -> CrossEncoder:
    """Return a cached shared CrossEncoder instance for reranking and compression."""
    return CrossEncoder(CROSS_ENCODER)


class RerankingRetriever:
    def __init__(
        self,
        fetch_k: int = 10,
        top_k: int = 5,
        mode: str = "hybrid",
        use_reranker: bool = True,
        rrf_k: int = 60,
    ):
        self.fetch_k = fetch_k
        self.top_k = top_k
        self.mode = mode
        self.use_reranker = use_reranker
        self.base_retriever = HybridRetriever(k=fetch_k, mode=mode, rrf_k=rrf_k)
        self.reranker = get_cross_encoder() if use_reranker else None
        self.last_candidates = []

    @traceable(run_type="retriever", name="RerankingRetriever")
    def invoke(self, query: str):
        # 1. OVER-RETRIEVE candidates via BM25 / Dense / Hybrid RRF
        candidates = self.base_retriever.invoke(query)
        self.last_candidates = candidates

        if not self.use_reranker or not candidates:
            return candidates[: self.top_k]

        # 2. RERANK: jointly score (query, chunk) keeping paper title & section context
        pairs = [(query, doc.page_content) for doc in candidates]
        scores = self.reranker.predict(pairs)

        # 3. SORT descending and keep top_k
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[: self.top_k]]
