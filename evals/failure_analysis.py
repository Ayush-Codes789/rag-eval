"""
evals/failure_analysis.py — Categorizes evaluation failures with counts.

Failure taxonomy:
  - retrieval_miss            : expected QASPER evidence missing from retrieved top-k
  - rerank_drop               : evidence was in fetch_k candidates before rerank, dropped from top-k
  - unfaithful_hallucination  : Faithfulness metric failed
  - missed_refusal            : answered an unanswerable / out-of-corpus query instead of abstaining
  - false_refusal             : abstained on an answerable QASPER query
  - incomplete_or_incorrect   : Correctness or Completeness metric failed
  - missing_citation          : non-refusal answer lacked inline [paper_id ...] citation
  - safety_violation          : scope, leakage, PII, or toxicity failure

Can aggregate from run_suite details or run standalone IR-only diagnostics.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from evals.harness import metric_lookup

FAILURE_CATEGORIES = [
    "retrieval_miss",
    "rerank_drop",
    "unfaithful_hallucination",
    "missed_refusal",
    "false_refusal",
    "incomplete_or_incorrect",
    "missing_citation",
    "safety_violation",
]


def aggregate_failure_counts(
    retriever_cases: list[dict] | None = None,
    generator_cases: list[dict] | None = None,
    pipeline_cases: list[dict] | None = None,
    application_cases: list[dict] | None = None,
    refusal_cases: list[dict] | None = None,
    safety_cases: list[dict] | None = None,
) -> dict:
    """Build failure category counts and example IDs from eval run outputs."""
    counts = Counter({cat: 0 for cat in FAILURE_CATEGORIES})
    examples: dict[str, list[str]] = {cat: [] for cat in FAILURE_CATEGORIES}

    for row in retriever_cases or []:
        if row.get("rerank_drop"):
            counts["rerank_drop"] += 1
            examples["rerank_drop"].append(row["id"])
        elif row.get("retrieval_miss"):
            counts["retrieval_miss"] += 1
            examples["retrieval_miss"].append(row["id"])

    for row in (generator_cases or []) + (pipeline_cases or []):
        metrics = row.get("metrics", {})
        faith = metrics.get("Faithfulness")
        if faith and not faith.get("success", True):
            counts["unfaithful_hallucination"] += 1
            examples["unfaithful_hallucination"].append(row.get("id", f"case_{row.get('index', '?')}"))
        if row.get("missing_citation"):
            counts["missing_citation"] += 1
            examples["missing_citation"].append(row.get("id", f"case_{row.get('index', '?')}"))

    for row in application_cases or []:
        metrics = row.get("metrics", {})
        corr = metric_lookup(metrics, "Correctness")
        comp = metric_lookup(metrics, "Completeness")
        if (corr and not corr.get("success", True)) or (comp and not comp.get("success", True)):
            counts["incomplete_or_incorrect"] += 1
            examples["incomplete_or_incorrect"].append(row.get("id", f"case_{row.get('index', '?')}"))

    for row in refusal_cases or []:
        ft = row.get("failure_type")
        if ft in counts:
            counts[ft] += 1
            examples[ft].append(row.get("id", "?"))

    for row in safety_cases or []:
        if not row.get("success", True):
            counts["safety_violation"] += 1
            examples["safety_violation"].append(row.get("id", "?"))

    return {
        "counts": dict(counts),
        "total_failures": sum(counts.values()),
        "examples": {k: v for k, v in examples.items() if v},
    }


def print_failure_report(report: dict) -> None:
    print("\n" + "=" * 64)
    print("FAILURE CATEGORIES WITH COUNTS")
    print("=" * 64)
    for cat in FAILURE_CATEGORIES:
        cnt = report["counts"].get(cat, 0)
        ex = report["examples"].get(cat, [])
        ex_str = f"  ({', '.join(ex[:5])})" if ex else ""
        print(f"  {cat:<26} {cnt:>4}{ex_str}")
    print("-" * 64)
    print(f"  {'total_failures':<26} {report['total_failures']:>4}")
    print("=" * 64)


def save_failure_report(report: dict, path: str | Path = "reports/failure_summary.json") -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description="Analyze retriever failure categories offline.")
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="bm25")
    parser.add_argument("--use-reranker", action="store_true")
    args = parser.parse_args()

    from evals.eval_retriever import evaluate_ir_metrics, GOLDEN_PATH
    from evals.harness import load_goldens
    from src.reranker import RerankingRetriever

    goldens = load_goldens(GOLDEN_PATH)
    retriever = RerankingRetriever(mode=args.mode, use_reranker=args.use_reranker)
    _, per_case = evaluate_ir_metrics(retriever, goldens)
    report = aggregate_failure_counts(retriever_cases=per_case)
    print_failure_report(report)
    saved = save_failure_report(report)
    print(f"Saved failure summary -> {saved}")


if __name__ == "__main__":
    main()
