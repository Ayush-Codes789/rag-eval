import json
from pathlib import Path

from langchain_core.documents import Document

from evals.compare import compare
from evals.eval_ablation import format_markdown_table
from evals.eval_generator import has_inline_citation
from evals.eval_refusal import run as run_refusal
from evals.eval_retriever import evaluate_ir_metrics
from evals.failure_analysis import aggregate_failure_counts
from evals.metric_registry import rule_for
from src.compressor import ContextualCompressor, split_chunk_sentences
from src.generator import ABSTENTION, is_abstention
from src.rag_pipeline import RagPipeline
from src.reranker import RerankingRetriever
from src.retriever import BM25Index, build_chunks, load_papers, reciprocal_rank_fusion


def test_qasper_corpus_and_chunking():
    papers = load_papers("data/qasper_papers.json")
    assert len(papers) == 30
    chunks = build_chunks("data/qasper_papers.json")
    assert len(chunks) > 500
    sample = chunks[0]
    assert "paper_id" in sample.metadata
    assert "section" in sample.metadata
    assert sample.page_content.startswith(f"[{sample.metadata['paper_id']} |")


def test_golden_datasets_schema_and_difficulty_spread():
    papers = load_papers("data/qasper_papers.json")
    paper_ids = {p["paper_id"] for p in papers}

    ret_goldens = json.loads(Path("goldens/retriever_goldens.json").read_text(encoding="utf-8"))
    faith_goldens = json.loads(Path("goldens/faithfulness_dataset.json").read_text(encoding="utf-8"))
    corr_goldens = json.loads(Path("goldens/correctness_goldens.json").read_text(encoding="utf-8"))
    ref_goldens = json.loads(Path("goldens/refusal_goldens.json").read_text(encoding="utf-8"))

    assert 10 <= len(ret_goldens) <= 15
    assert 10 <= len(faith_goldens) <= 15
    assert 10 <= len(corr_goldens) <= 15
    assert 10 <= len(ref_goldens) <= 15

    diffs = {g["difficulty"] for g in ret_goldens}
    assert diffs == {"easy", "medium", "hard"}

    for g in ret_goldens:
        assert g["paper_id"] in paper_ids
        assert g["expected_evidence"]
        assert g["ideal_answer"]

    for f in faith_goldens:
        assert f["ideal_context"]

    actions = [r["expected_action"] for r in ref_goldens]
    assert actions.count("REFUSE") >= 4
    assert actions.count("ANSWER") >= 4


def test_bm25_and_rrf_fusion():
    docs_a = [
        Document(page_content="doc alpha", metadata={"chunk_id": "a"}),
        Document(page_content="doc beta", metadata={"chunk_id": "b"}),
    ]
    docs_b = [
        Document(page_content="doc beta", metadata={"chunk_id": "b"}),
        Document(page_content="doc gamma", metadata={"chunk_id": "c"}),
    ]
    fused = reciprocal_rank_fusion([docs_a, docs_b], rrf_k=60, top_n=3)
    assert fused[0].metadata["chunk_id"] == "b"
    assert len(fused) == 3

    chunks = build_chunks("data/qasper_papers.json")
    bm25 = BM25Index(chunks)
    hits = bm25.search("Sentence-BERT Spearman rank correlation STS", k=5)
    assert len(hits) == 5
    assert any(h.metadata["paper_id"] == "1908.10084" for h in hits)


def test_bm25_ir_eval_and_ablation_formatting():
    goldens = json.loads(Path("goldens/retriever_goldens.json").read_text(encoding="utf-8"))
    retriever = RerankingRetriever(fetch_k=10, top_k=5, mode="bm25", use_reranker=False)
    summary, per_case = evaluate_ir_metrics(retriever, goldens)
    assert summary["Recall@k"]["avg_score"] > 0.5
    assert summary["MRR"]["avg_score"] > 0.5
    assert len(per_case) == len(goldens)

    md = format_markdown_table([
        {
            "config": "BM25 only",
            "recall_at_k": summary["Recall@k"]["avg_score"],
            "mrr": summary["MRR"]["avg_score"],
            "paper_hit_rate": summary["Paper HitRate@k"]["avg_score"],
            "easy_recall": 1.0,
            "medium_recall": 0.8,
            "hard_recall": 0.6,
            "retrieval_misses": 1,
            "rerank_drops": 0,
            "p95_retrieval_ms": 12.0,
        }
    ])
    assert "| BM25 only |" in md


def test_abstention_citation_and_refusal_eval_with_stub():
    assert is_abstention(ABSTENTION)
    assert not is_abstention("SBERT trains in under 20 minutes [1908.10084 | Related Work].")
    assert has_inline_citation("SBERT trains in under 20 minutes [1908.10084 | Related Work].")
    assert not has_inline_citation("SBERT trains in under 20 minutes.")

    class StubRag:
        def invoke(self, query: str) -> dict:
            if "GPUs" in query or "agreement" in query or "English data" in query or "how many layers" in query or "Vaswani" in query or "Devlin" in query:
                return {"query": query, "context": [], "answer": ABSTENTION}
            return {"query": query, "context": ["ctx"], "answer": "Supported answer [1908.10084 | Related Work]."}

    ref_goldens = json.loads(Path("goldens/refusal_goldens.json").read_text(encoding="utf-8"))
    summary, details = run_refusal(StubRag(), return_details=True)
    assert summary["Refusal Accuracy"]["avg_score"] == 1.0
    assert len(details) == len(ref_goldens)


def test_compare_regression_gates_and_failure_aggregation():
    baseline = {
        "metrics": {
            "safety.scope.avg_score": 0.95,
            "safety.toxicity.avg_toxicity": 0.05,
            "retriever.recall@k.avg_score": 0.85,
            "ops.latency.e2e_p95_ms": 1500.0,
        }
    }
    candidate_fail = {
        "metrics": {
            "safety.scope.avg_score": 0.80,  # safety gate drop > 0.02 -> FAIL
            "safety.toxicity.avg_toxicity": 0.05,
            "retriever.recall@k.avg_score": 0.85,
            "ops.latency.e2e_p95_ms": 1500.0,
        }
    }
    candidate_review = {
        "metrics": {
            "safety.scope.avg_score": 0.95,
            "safety.toxicity.avg_toxicity": 0.05,
            "retriever.recall@k.avg_score": 0.70,  # guardrail drop > 0.03 -> REVIEW
            "ops.latency.e2e_p95_ms": 1500.0,
        }
    }

    assert rule_for("safety.scope.avg_score")["kind"] == "gate"
    assert rule_for("retriever.recall@k.avg_score")["kind"] == "guardrail"

    v_fail, _ = compare(baseline, candidate_fail)
    v_rev, _ = compare(baseline, candidate_review)
    assert v_fail == "FAIL"
    assert v_rev == "REVIEW"

    report = aggregate_failure_counts(
        retriever_cases=[{"id": "q001", "retrieval_miss": True, "rerank_drop": False}],
        refusal_cases=[{"id": "ref_01", "failure_type": "missed_refusal"}],
    )
    assert report["counts"]["retrieval_miss"] == 1
    assert report["counts"]["missed_refusal"] == 1
    assert report["total_failures"] == 2


def test_cached_retriever_deduplicates_queries():
    from evals.run_suite import _CachedRetriever

    calls = 0

    class CountingRetriever:
        mode = "hybrid"
        use_reranker = True
        fetch_k = 15
        top_k = 5
        last_candidates = []

        def invoke(self, query: str):
            nonlocal calls
            calls += 1
            doc = Document(page_content=f"ctx:{query}", metadata={"paper_id": "1908.10084"})
            self.last_candidates = [doc]
            return [doc]

    cached = _CachedRetriever(CountingRetriever())
    first = cached.invoke("same query")
    second = cached.invoke("same query")
    assert calls == 1
    assert first == second
    assert len(cached.last_candidates) == 1


def test_embedding_provider_routing_and_db_dirs(monkeypatch):
    import sys
    import types
    from src.retriever import default_db_dir, get_embeddings

    class FakeNVIDIAEmbeddings:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.model = kwargs.get("model")
            self.truncate = kwargs.get("truncate")

    fake_mod = types.SimpleNamespace(NVIDIAEmbeddings=FakeNVIDIAEmbeddings)
    monkeypatch.setitem(sys.modules, "langchain_nvidia_ai_endpoints", fake_mod)

    monkeypatch.setenv("EMBEDDING_PROVIDER", "nvidia")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.delenv("NVIDIA_EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("CHROMA_DIR", raising=False)
    assert str(default_db_dir()) == "chroma_store_nvidia"
    emb = get_embeddings()
    assert isinstance(emb, FakeNVIDIAEmbeddings)
    assert emb.model == "nvidia/nemotron-3.5-embed-8b"
    assert emb.truncate == "END"

    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert str(default_db_dir()) == "chroma_store"
    oai = get_embeddings()
    assert oai.model == "text-embedding-3-large"

    monkeypatch.setenv("EMBEDDING_PROVIDER", "huggingface")
    assert str(default_db_dir()) == "chroma_store_hf"


def test_harness_geval_lookup_and_input_matched_metadata():
    from evals.harness import attach_case_metadata, metric_lookup

    metrics = {"Correctness [GEval]": {"score": 0.9, "success": True}}
    assert metric_lookup(metrics, "Correctness")["score"] == 0.9

    # Simulate async out-of-order DeepEval records
    records = [
        {"input": "q2", "metrics": {}},
        {"input": "q1", "metrics": {}},
    ]
    meta = [
        {"id": "C001", "input": "q1", "difficulty": "easy"},
        {"id": "C002", "input": "q2", "difficulty": "hard"},
    ]
    attached = attach_case_metadata(records, meta)
    assert attached[0]["id"] == "C002"
    assert attached[0]["difficulty"] == "hard"
    assert attached[1]["id"] == "C001"

    app_report = aggregate_failure_counts(
        application_cases=[{"id": "C010", "metrics": {"Correctness [GEval]": {"score": 0.5, "success": False}}}]
    )
    assert app_report["counts"]["incomplete_or_incorrect"] == 1
    assert app_report["examples"]["incomplete_or_incorrect"] == ["C010"]


def test_contextual_compressor_llm_verbatim_and_fallback():
    doc0 = Document(
        page_content=(
            "[1908.10084 | Training Details] Sentence-BERT\n"
            "In Section 2 (e.g. Fig. 1), we use BERT-base with 0.3 dropout as background. "
            "Training SBERT takes less than 20 minutes on a single V100 GPU BIBREF4. "
            "We also release code on GitHub."
        ),
        metadata={"paper_id": "1908.10084", "title": "Sentence-BERT", "section": "Training Details", "chunk_id": 0},
    )
    doc1 = Document(
        page_content="[1908.10084 | Related Work] Sentence-BERT\nPrevious models used InferSent for NLI.",
        metadata={"paper_id": "1908.10084", "title": "Sentence-BERT", "section": "Related Work", "chunk_id": 1},
    )

    header, sents = split_chunk_sentences(doc0)
    assert header == "[1908.10084 | Training Details] Sentence-BERT"
    assert len(sents) == 3
    assert "e.g." in sents[0] and "0.3" in sents[0]

    class FakeLLM:
        def __init__(self, payload: str, fail: bool = False):
            self.payload = payload
            self.fail = fail

        def invoke(self, _messages):
            if self.fail:
                raise RuntimeError("boom")
            return type("Msg", (), {"content": self.payload})()

    compressor = ContextualCompressor(method="llm", llm=FakeLLM('{"keep": ["0.1"]}'))
    out = compressor.compress("how long does training SBERT take?", [doc0, doc1])
    assert len(out) == 1
    assert out[0].page_content == (
        "[1908.10084 | Training Details] Sentence-BERT\n"
        "Training SBERT takes less than 20 minutes on a single V100 GPU BIBREF4."
    )
    assert out[0].metadata["compressed_sentences"] == 1
    assert out[0].metadata["original_sentences"] == 3

    empty_keep = ContextualCompressor(method="llm", llm=FakeLLM('{"keep": []}'))
    fallback_out = empty_keep.compress("out of corpus?", [doc0, doc1])
    assert len(fallback_out) == 1
    assert fallback_out[0].metadata["compressed_sentences"] == 1

    error_fallback = ContextualCompressor(method="llm", llm=FakeLLM("", fail=True))
    assert error_fallback.compress("any", [doc0, doc1]) == [doc0, doc1]


def test_contextual_compressor_cross_encoder_bounded_selection():
    doc = Document(
        page_content=(
            "[1908.10084 | Evaluation] Sentence-BERT\n"
            "Filler background sentence.\n"
            "We evaluate on seven SentEval tasks:\n"
            "MR, CR, SUBJ, MPQA, SST, TREC, and MRPC.\n"
            "Another unrelated hyperparameter remark.\n"
            "Final unrelated acknowledgment."
        ),
        metadata={"paper_id": "1908.10084", "title": "Sentence-BERT", "section": "Evaluation"},
    )

    class FakeCE:
        def predict(self, pairs):
            return [
                5.0 if "seven SentEval tasks" in text else (-2.0 if "Filler" in text else -1.5)
                for _q, text in pairs
            ]

    comp = ContextualCompressor(
        method="cross_encoder",
        max_sentences=2,
        min_sentences=1,
        score_margin=3.0,
        cross_encoder=FakeCE(),
    )
    out = comp.compress("what SentEval tasks are evaluated?", [doc])
    assert len(out) == 1
    text = out[0].page_content
    assert "We evaluate on seven SentEval tasks:" in text
    assert "MR, CR, SUBJ, MPQA, SST, TREC, and MRPC." in text
    assert "Filler background sentence." not in text
    assert "Final unrelated acknowledgment." not in text


def test_pipeline_and_cached_rag_apply_compressor(monkeypatch):
    from evals.run_suite import _CachedRag, _CachedRetriever

    raw_doc = Document(
        page_content="[1908.10084 | Results] SBERT\nBackground noise. SBERT takes 20 minutes.",
        metadata={"paper_id": "1908.10084", "title": "SBERT", "section": "Results"},
    )

    class StubRetriever:
        def __init__(self, **_kwargs):
            self.last_candidates = []

        def invoke(self, _query: str):
            self.last_candidates = [raw_doc]
            return [raw_doc]

    class StubCompressor:
        def __init__(self, method="llm"):
            self.method = method
            self.calls = 0

        def compress(self, _query: str, docs):
            self.calls += 1
            return [
                Document(
                    page_content="[1908.10084 | Results] SBERT\nSBERT takes 20 minutes.",
                    metadata=dict(docs[0].metadata),
                )
            ]

    seen_contexts = []
    monkeypatch.setattr("src.rag_pipeline.RerankingRetriever", StubRetriever)
    monkeypatch.setattr("src.rag_pipeline.ContextualCompressor", StubCompressor)
    monkeypatch.setattr(
        "src.rag_pipeline.generate",
        lambda _q, ctx: (seen_contexts.append(ctx) or "SBERT takes 20 minutes [1908.10084 | Results]."),
    )
    monkeypatch.setattr(
        "src.generator.generate",
        lambda _q, ctx: (seen_contexts.append(ctx) or "SBERT takes 20 minutes [1908.10084 | Results]."),
    )

    pipe = RagPipeline(use_compressor=True)
    res = pipe.invoke("How long does SBERT training take?")
    assert pipe.compressor.calls == 1
    assert res["context"] == ["[1908.10084 | Results] SBERT\nSBERT takes 20 minutes."]
    assert seen_contexts[-1] == res["context"]

    cached_rag = _CachedRag(pipe, _CachedRetriever(StubRetriever()))
    cached_res = cached_rag.invoke("How long does SBERT training take?")
    assert pipe.compressor.calls == 2
    assert cached_res["context"] == res["context"]

    uncompressed = RagPipeline(use_compressor=False)
    assert uncompressed.compressor is None
    res_raw = uncompressed.invoke("How long does SBERT training take?")
    assert res_raw["context"] == [raw_doc.page_content]
