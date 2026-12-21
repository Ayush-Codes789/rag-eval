"""
evals/eval_ablation.py — Retrieval ablation study & Markdown table generator.

Compares configurations on goldens/retriever_goldens.json:
  1. BM25 only
  2. Dense only (Chroma)
  3. Hybrid (BM25 + Dense + RRF)
  4. Hybrid + Cross-Encoder Rerank

Produces a printed Markdown ablation table and saves reports/ablation_table.md +
reports/ablation.json.

Run from the project root:
    python -m evals.eval_ablation
    python -m evals.eval_ablation --modes bm25
    python -m evals.eval_ablation --with-deepeval
"""

import argparse
import json
import math
import os
from pathlib import Path

from evals.eval_retriever import evaluate_ir_metrics, GOLDEN_PATH
from evals.harness import load_goldens
from src.reranker import RerankingRetriever

CONFIGS = [
    {"name": "BM25 only",                   "key": "bm25",          "mode": "bm25",   "use_reranker": False},
    {"name": "Dense only (Chroma)",         "key": "dense",         "mode": "dense",  "use_reranker": False},
    {"name": "Hybrid (BM25 + Dense + RRF)", "key": "hybrid_rrf",    "mode": "hybrid", "use_reranker": False},
    {"name": "Hybrid + Cross-Encoder",      "key": "hybrid_rerank", "mode": "hybrid", "use_reranker": True},
]


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * 0.95
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return s[int(k)]
    return s[lo] * (hi - k) + s[hi] * (k - lo)


def run_ablation(
    modes: list[str] | None = None,
    fetch_k: int = 15,
    top_k: int = 5,
    with_deepeval: bool = False,
) -> list[dict]:
    goldens = load_goldens(GOLDEN_PATH)
    rows = []

    selected = CONFIGS
    if modes:
        selected = [c for c in CONFIGS if c["key"] in modes or c["mode"] in modes]

    for cfg in selected:
        print(f"\n[ablation] running: {cfg['name']} ...")
        retriever = RerankingRetriever(
            fetch_k=fetch_k,
            top_k=top_k,
            mode=cfg["mode"],
            use_reranker=cfg["use_reranker"],
        )
        ir_summary, per_case = evaluate_ir_metrics(retriever, goldens)
        latencies = [c["latency_ms"] for c in per_case]

        by_diff = {}
        for diff in ("easy", "medium", "hard"):
            d_rows = [c for c in per_case if c["difficulty"] == diff]
            by_diff[diff] = (
                sum(c["recall_at_k"] for c in d_rows) / len(d_rows) if d_rows else 0.0
            )

        row = {
            "config": cfg["name"],
            "key": cfg["key"],
            "recall_at_k": round(ir_summary["Recall@k"]["avg_score"], 4),
            "mrr": round(ir_summary["MRR"]["avg_score"], 4),
            "paper_hit_rate": round(ir_summary["Paper HitRate@k"]["avg_score"], 4),
            "easy_recall": round(by_diff["easy"], 4),
            "medium_recall": round(by_diff["medium"], 4),
            "hard_recall": round(by_diff["hard"], 4),
            "p95_retrieval_ms": round(_p95(latencies), 1),
            "retrieval_misses": sum(1 for c in per_case if c["retrieval_miss"]),
            "rerank_drops": sum(1 for c in per_case if c["rerank_drop"]),
        }

        if with_deepeval:
            from evals.eval_retriever import run as run_retriever_eval
            full_summary = run_retriever_eval(retriever, ir_only=False)
            if "Contextual Recall" in full_summary:
                row["ctx_recall"] = round(full_summary["Contextual Recall"]["avg_score"], 4)
            if "Contextual Precision" in full_summary:
                row["ctx_precision"] = round(full_summary["Contextual Precision"]["avg_score"], 4)

        rows.append(row)

    return rows


def format_markdown_table(rows: list[dict]) -> str:
    has_deepeval = any("ctx_recall" in r for r in rows)
    headers = [
        "Configuration",
        "Recall@5",
        "MRR",
        "PaperHit@5",
        "Easy / Med / Hard Recall",
        "Misses",
        "RerankDrops",
        "p95 Latency (ms)",
    ]
    if has_deepeval:
        headers.extend(["CtxRecall", "CtxPrecision"])

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        cols = [
            r["config"],
            f"{r['recall_at_k']:.3f}",
            f"{r['mrr']:.3f}",
            f"{r['paper_hit_rate']:.3f}",
            f"{r['easy_recall']:.2f} / {r['medium_recall']:.2f} / {r['hard_recall']:.2f}",
            str(r["retrieval_misses"]),
            str(r["rerank_drops"]),
            f"{r['p95_retrieval_ms']:.1f}",
        ]
        if has_deepeval:
            cols.append(f"{r.get('ctx_recall', float('nan')):.3f}")
            cols.append(f"{r.get('ctx_precision', float('nan')):.3f}")
        lines.append("| " + " | ".join(cols) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Run retrieval ablation study and write Markdown table.")
    parser.add_argument("--modes", nargs="+", default=None, help="Subset of keys/modes to run (e.g. bm25 dense hybrid_rrf hybrid_rerank)")
    parser.add_argument("--fetch-k", type=int, default=15)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--with-deepeval", action="store_true", help="Include LLM-judged ContextualRecall & ContextualPrecision")
    args = parser.parse_args()

    rows = run_ablation(
        modes=args.modes,
        fetch_k=args.fetch_k,
        top_k=args.top_k,
        with_deepeval=args.with_deepeval,
    )
    table_md = format_markdown_table(rows)
    print("\n" + table_md + "\n")

    os.makedirs("reports", exist_ok=True)
    Path("reports/ablation_table.md").write_text(table_md + "\n", encoding="utf-8")
    Path("reports/ablation.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("Saved reports/ablation_table.md and reports/ablation.json")


if __name__ == "__main__":
    main()
