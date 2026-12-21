"""
evals/eval_retriever.py — Component-level retriever evaluation.

Combines:
  1. Deterministic IR metrics against QASPER evidence probes & paper IDs:
       - Recall@k (evidence probe coverage in top-k chunks)
       - MRR (reciprocal rank of first relevant evidence match)
       - Paper HitRate@k (correct paper_id appears in top-k)
       - Difficulty breakdown (easy / medium / hard) + rerank drop diagnostics
  2. DeepEval LLM-as-judge retriever metrics (when run without --ir-only):
       - ContextualRecallMetric
       - ContextualPrecisionMetric

Run standalone:
    python -m evals.eval_retriever
    python -m evals.eval_retriever --ir-only --mode bm25
"""

import argparse
from collections import defaultdict
import time

from dotenv import load_dotenv

from evals.harness import load_goldens, print_summary, summarize_by_metric, wrap_deterministic_metric
from src.reranker import RerankingRetriever

load_dotenv()

GOLDEN_PATH = "goldens/retriever_goldens.json"
JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7


def _doc_matches_probe(doc, probe: str, paper_id: str) -> bool:
    if doc.metadata.get("paper_id") != paper_id:
        return False
    # Check both full probe and 55-char prefix in case of chunk boundary split
    probe_clean = probe.strip()
    return probe_clean in doc.page_content or probe_clean[:55] in doc.page_content


def evaluate_ir_metrics(retriever, goldens: list[dict]) -> tuple[dict, list[dict]]:
    """Compute deterministic Recall@k, MRR, Paper HitRate@k, and latency per query."""
    recall_scores = []
    mrr_scores = []
    paper_hits = []
    latencies_ms = []
    per_case = []

    for g in goldens:
        t0 = time.perf_counter()
        retrieved = retriever.invoke(g["query"])
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies_ms.append(elapsed_ms)

        probes = g.get("expected_evidence", [])
        paper_id = g["paper_id"]

        # Evidence recall@k: fraction of expected evidence probes matched anywhere in top-k
        matched_probes = 0
        for probe in probes:
            if any(_doc_matches_probe(doc, probe, paper_id) for doc in retrieved):
                matched_probes += 1
        recall = matched_probes / len(probes) if probes else 0.0

        # Evidence MRR: reciprocal rank of first top-k chunk matching any evidence probe
        first_rank = None
        for rank, doc in enumerate(retrieved, start=1):
            if any(_doc_matches_probe(doc, probe, paper_id) for probe in probes):
                first_rank = rank
                break
        mrr = (1.0 / first_rank) if first_rank is not None else 0.0

        # Paper-level hit@k
        paper_hit = 1.0 if any(doc.metadata.get("paper_id") == paper_id for doc in retrieved) else 0.0

        # Check if cross-encoder reranker dropped an evidence chunk that was in fetch_k candidates
        candidates = getattr(retriever, "last_candidates", []) or []
        use_reranker = bool(getattr(retriever, "use_reranker", False))
        cand_had_evidence = any(
            _doc_matches_probe(doc, probe, paper_id)
            for doc in candidates
            for probe in probes
        )
        rerank_drop = bool(use_reranker and cand_had_evidence and first_rank is None)

        recall_scores.append(recall)
        mrr_scores.append(mrr)
        paper_hits.append(paper_hit)
        per_case.append({
            "id": g["id"],
            "difficulty": g.get("difficulty", "unknown"),
            "paper_id": paper_id,
            "recall_at_k": recall,
            "mrr": mrr,
            "paper_hit": paper_hit,
            "latency_ms": elapsed_ms,
            "retrieval_miss": first_rank is None,
            "rerank_drop": rerank_drop,
            "retrieved_docs": retrieved,
        })

    ir_summary = {
        "Recall@k": wrap_deterministic_metric(recall_scores, threshold=THRESHOLD),
        "MRR": wrap_deterministic_metric(mrr_scores, threshold=0.5),
        "Paper HitRate@k": wrap_deterministic_metric(paper_hits, threshold=1.0),
    }
    return ir_summary, per_case


def print_difficulty_breakdown(per_case: list[dict]) -> None:
    by_diff = defaultdict(list)
    for row in per_case:
        by_diff[row["difficulty"]].append(row)

    print("\nRetriever IR breakdown by difficulty:")
    print(f"  {'difficulty':<10} {'n':>3}  {'Recall@k':>9}  {'MRR':>8}  {'PaperHit':>9}  {'Miss':>5}  {'RerankDrop':>10}")
    for diff in ("easy", "medium", "hard"):
        rows = by_diff.get(diff, [])
        if not rows:
            continue
        n = len(rows)
        rec = sum(r["recall_at_k"] for r in rows) / n
        mrr = sum(r["mrr"] for r in rows) / n
        hit = sum(r["paper_hit"] for r in rows) / n
        miss = sum(1 for r in rows if r["retrieval_miss"])
        drop = sum(1 for r in rows if r["rerank_drop"])
        print(f"  {diff:<10} {n:>3}  {rec:>9.3f}  {mrr:>8.3f}  {hit:>9.3f}  {miss:>5}  {drop:>10}")


def run(retriever, ir_only: bool = False, return_details: bool = False):
    goldens = load_goldens(GOLDEN_PATH)

    # 1. Deterministic IR metrics
    summary, per_case = evaluate_ir_metrics(retriever, goldens)
    print_difficulty_breakdown(per_case)

    if ir_only:
        return (summary, per_case) if return_details else summary

    # 2. DeepEval LLM-as-judge contextual metrics
    from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
    from deepeval.test_case import LLMTestCase
    from evals.harness import deepeval_evaluate

    test_cases = []
    for g, case in zip(goldens, per_case):
        retrieval_context = [doc.page_content for doc in case["retrieved_docs"]]
        test_cases.append(
            LLMTestCase(
                input=g["query"],
                expected_output=g["ideal_answer"],
                retrieval_context=retrieval_context,
                actual_output="(generator not evaluated in this run)",
            )
        )

    metrics = [
        ContextualRecallMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        ContextualPrecisionMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    ]

    result = deepeval_evaluate(
        test_cases=test_cases,
        metrics=metrics,
        hyperparameters={
            "retriever": getattr(retriever, "mode", "hybrid"),
            "use_reranker": getattr(retriever, "use_reranker", True),
            "fetch_k": getattr(retriever, "fetch_k", 10),
            "top_k": getattr(retriever, "top_k", 5),
            "judge_model": JUDGE_MODEL,
            "golden_set": GOLDEN_PATH,
        },
    )
    summary.update(summarize_by_metric(result))
    return (summary, per_case) if return_details else summary


def run_local(mode: str = "hybrid", use_reranker: bool = True, ir_only: bool = False):
    retriever = RerankingRetriever(mode=mode, use_reranker=use_reranker)
    return run(retriever, ir_only=ir_only)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate QASPER retriever.")
    parser.add_argument("--ir-only", action="store_true", help="Run deterministic Recall@k & MRR without LLM judge")
    parser.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()

    res = run_local(mode=args.mode, use_reranker=not args.no_rerank, ir_only=args.ir_only)
    print_summary("retriever", res)
