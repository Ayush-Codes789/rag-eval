"""
src/rag_pipeline.py — End-to-end Hybrid RAG Pipeline with LangSmith tracing.

Flow: Query -> Hybrid Retrieval (BM25 + Dense + RRF) -> Cross-Encoder Rerank
      -> Contextual Sentence Compression -> Cited, Refusal-Aware Generation
"""

from langsmith import traceable

from src.compressor import ContextualCompressor
from src.generator import generate, is_abstention
from src.reranker import RerankingRetriever


class RagPipeline:
    def __init__(
        self,
        fetch_k: int = 15,
        top_k: int = 5,
        mode: str = "hybrid",
        use_reranker: bool = True,
        use_compressor: bool = True,
        compressor_method: str = "llm",
    ):
        self.fetch_k = fetch_k
        self.top_k = top_k
        self.mode = mode
        self.use_reranker = use_reranker
        self.use_compressor = use_compressor
        self.compressor_method = compressor_method
        self.retriever = RerankingRetriever(
            fetch_k=fetch_k,
            top_k=top_k,
            mode=mode,
            use_reranker=use_reranker,
        )
        self.compressor = (
            ContextualCompressor(method=compressor_method) if use_compressor else None
        )

    @traceable(run_type="chain", name="RagPipeline")
    def invoke(self, query: str) -> dict:
        # 1. RETRIEVE + RERANK
        docs = self.retriever.invoke(query)

        # 2. CONTEXTUAL COMPRESSION (post-top_k verbatim sentence extraction)
        if self.compressor is not None:
            docs = self.compressor.compress(query, docs)

        # 3. UNPACK context + structured citation metadata
        context = [doc.page_content for doc in docs]
        citations = [
            {
                "paper_id": doc.metadata.get("paper_id", ""),
                "title": doc.metadata.get("title", ""),
                "section": doc.metadata.get("section", ""),
            }
            for doc in docs
        ]

        # 4. GENERATE cited, refusal-aware answer
        answer = generate(query, context)

        return {
            "query": query,
            "context": context,
            "citations": citations,
            "answer": answer,
            "abstained": is_abstention(answer),
        }


if __name__ == "__main__":
    rag = RagPipeline()
    result = rag.invoke("In Sentence-BERT, how long does training SBERT take?")
    print("QUERY:     ", result["query"])
    print("ABSTAINED: ", result["abstained"])
    print("ANSWER:    ", result["answer"])
    print("\nCONTEXT CHUNKS:")
    for i, chunk in enumerate(result["context"]):
        print(f"  [{i}] {chunk[:140]}...")
