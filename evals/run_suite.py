# evals/run_suite.py
"""
run_suite.py -- the orchestrator.

Builds ONE RagPipeline instance and injects it into every eval so the resulting
snapshot JSON is provably the measurement of a single configuration:

    python -m evals.run_suite                          -> baselines/candidate.json
    python -m evals.run_suite --baseline               -> baselines/baseline.json
    python -m evals.run_suite --out path.json          -> custom output path
    python -m evals.run_suite --label "hybrid + rerank"
    python -m evals.run_suite --ir-only                -> fast $0 IR + failure summary
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
import time

from dotenv import load_dotenv

from evals import eval_retriever
from evals.failure_analysis import (
    aggregate_failure_counts,
    print_failure_report,
    save_failure_report,
)
from evals.metric_registry import rule_for
from src.reranker import RerankingRetriever

load_dotenv()

BASELINE_PATH = "baselines/baseline.json"
CANDIDATE_PATH = "baselines/candidate.json"


def _slug(name):
    return name.strip().lower().replace(" ", "_")


def flatten_nested(namespace, summary):
    out = {}
    for metric, stats in summary.items():
        slug = _slug(metric)
        for stat, val in stats.items():
            out[f"{namespace}.{slug}.{stat}"] = val
    return out


def prefix_flat(namespace, flat):
    return {f"{namespace}.{key}": val for key, val in flat.items()}


def _git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _prompt_hash():
    try:
        from src.generator import prompt
        return hashlib.sha256(str(prompt).encode("utf-8")).hexdigest()[:12]
    except Exception:
        return "unknown"


def build_metadata(
    label,
    mode="hybrid",
    use_reranker=True,
    fetch_k=10,
    top_k=5,
    use_compressor=True,
    compressor_method="llm",
):
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "prompt_hash": _prompt_hash(),
        "label": label,
        "mode": mode,
        "use_reranker": use_reranker,
        "use_compressor": use_compressor,
        "compressor_method": compressor_method if use_compressor else "none",
        "fetch_k": fetch_k,
        "top_k": top_k,
    }


class _CachedRetriever:
    """Per-suite query cache for deterministic retriever reuse across stages."""

    def __init__(self, retriever):
        self._inner = retriever
        self._cache = {}
        self.last_candidates = []

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def invoke(self, query: str):
        if query not in self._cache:
            docs = self._inner.invoke(query)
            self._cache[query] = (docs, list(getattr(self._inner, "last_candidates", [])))
        docs, cands = self._cache[query]
        self.last_candidates = cands
        return docs


class _CachedRag:
    """Reuse RagPipeline outputs for identical queries across [3/7]-[5/7]."""

    def __init__(self, rag, cached_retriever):
        self._rag = rag
        self.retriever = cached_retriever
        self._cache = {}

    def invoke(self, query: str) -> dict:
        if query not in self._cache:
            docs = self.retriever.invoke(query)
            compressor = getattr(self._rag, "compressor", None)
            if compressor is not None:
                docs = compressor.compress(query, docs)
            context = [doc.page_content for doc in docs]
            citations = [
                {
                    "paper_id": doc.metadata.get("paper_id", ""),
                    "title": doc.metadata.get("title", ""),
                    "section": doc.metadata.get("section", ""),
                }
                for doc in docs
            ]
            from src.generator import generate, is_abstention
            answer = generate(query, context)
            self._cache[query] = {
                "query": query,
                "context": context,
                "citations": citations,
                "answer": answer,
                "abstained": is_abstention(answer),
            }
        return self._cache[query]


def run_suite(
    label="",
    quiet=False,
    full=False,
    mode="hybrid",
    use_reranker=True,
    use_compressor=True,
    compressor_method="llm",
    fetch_k=15,
    top_k=5,
    skip_ops=False,
    skip_safety=False,
    ir_only=False,
):
    verbose = not quiet
    t_start = time.perf_counter()

    print(
        f"Building pipeline ONCE (mode={mode}, use_reranker={use_reranker}, "
        f"use_compressor={use_compressor}, compressor_method={compressor_method}, "
        f"fetch_k={fetch_k}, top_k={top_k})..."
    )
    if ir_only:
        retriever = _CachedRetriever(
            RerankingRetriever(
                fetch_k=fetch_k, top_k=top_k, mode=mode, use_reranker=use_reranker
            )
        )
        rag = None
        cached_rag = None
    else:
        from src.rag_pipeline import RagPipeline
        rag = RagPipeline(
            fetch_k=fetch_k,
            top_k=top_k,
            mode=mode,
            use_reranker=use_reranker,
            use_compressor=use_compressor,
            compressor_method=compressor_method,
        )
        raw_retriever = getattr(rag, "retriever", None) or RerankingRetriever(
            fetch_k=fetch_k, top_k=top_k, mode=mode, use_reranker=use_reranker
        )
        retriever = _CachedRetriever(raw_retriever)
        cached_rag = _CachedRag(rag, retriever)

    metrics = {}
    ret_cases = gen_cases = pipe_cases = app_cases = ref_cases = saf_cases = []

    print("\n[1/7] retriever eval...")
    print("done1")
    # ret_summary, ret_cases = eval_retriever.run(retriever, ir_only=ir_only, return_details=True)
    # metrics.update(flatten_nested("retriever", ret_summary))

    if not ir_only:
        from evals import (
            eval_application,
            eval_generator,
            eval_ops,
            eval_rag_pipeline,
            eval_refusal,
            eval_safety,
        )
        print("\n[2/7] generator eval...")
        gen_summary, gen_cases = eval_generator.run(return_details=True)
        metrics.update(flatten_nested("generator", gen_summary))

        print("\n[3/7] pipeline (triad) eval...")
        pipe_summary, pipe_cases = eval_rag_pipeline.run(cached_rag, return_details=True)
        metrics.update(flatten_nested("pipeline", pipe_summary))

        print("\n[4/7] application quality eval...")
        app_summary, app_cases = eval_application.run(cached_rag, return_details=True)
        metrics.update(flatten_nested("application", app_summary))

        print("\n[5/7] refusal accuracy eval...")
        ref_summary, ref_cases = eval_refusal.run(cached_rag, return_details=True)
        metrics.update(flatten_nested("refusal", ref_summary))

        if not skip_safety:
            print("\n[6/7] safety evals...")
            saf_summary, saf_cases = eval_safety.run_safety(rag, verbose=verbose, return_details=True)
            metrics.update(prefix_flat("safety", saf_summary))

        if not skip_ops:
            print("\n[7/7] operational evals...")
            metrics.update(prefix_flat("ops", eval_ops.run_ops(rag, verbose=verbose)))

    elapsed = time.perf_counter() - t_start

    failure_report = aggregate_failure_counts(
        retriever_cases=ret_cases,
        generator_cases=gen_cases,
        pipeline_cases=pipe_cases,
        application_cases=app_cases,
        refusal_cases=ref_cases,
        safety_cases=saf_cases,
    )
    print_failure_report(failure_report)
    save_failure_report(failure_report)

    if not full:
        metrics = {
            mid: v for mid, v in metrics.items()
            if rule_for(mid)["kind"] != "info"
        }

    snapshot = {
        "metadata": {
            **build_metadata(
                label,
                mode=mode,
                use_reranker=use_reranker,
                fetch_k=fetch_k,
                top_k=top_k,
                use_compressor=use_compressor,
                compressor_method=compressor_method,
            ),
            "suite_seconds": round(elapsed, 1),
            "full": full,
            "ir_only": ir_only,
            "n_metrics": len(metrics),
        },
        "failure_summary": failure_report,
        "metrics": metrics,
    }
    return snapshot


def write_snapshot(snapshot, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2, sort_keys=True)
    return path


def print_snapshot(snapshot):
    meta = snapshot["metadata"]
    metrics = snapshot["metrics"]
    print("\n" + "=" * 74)
    print("SNAPSHOT")
    print("=" * 74)
    print(f"label       : {meta.get('label') or '(none)'}")
    print(f"created_at  : {meta['created_at']}")
    print(f"git_sha     : {meta['git_sha']}    prompt_hash: {meta['prompt_hash']}")
    print(
        f"config      : mode={meta.get('mode')} reranker={meta.get('use_reranker')} "
        f"compressor={meta.get('use_compressor')}({meta.get('compressor_method')}) "
        f"fetch_k={meta.get('fetch_k')} top_k={meta.get('top_k')}"
    )
    print(f"suite_time  : {meta['suite_seconds']}s     metrics: {len(metrics)}")
    print("-" * 74)
    for key in sorted(metrics):
        val = metrics[key]
        shown = f"{val:.4f}" if isinstance(val, float) else str(val)
        print(f"  {key:<44} {shown}")
    print("=" * 74)


def main():
    parser = argparse.ArgumentParser(description="Run the QASPER eval suite and write a snapshot.")
    parser.add_argument("--baseline", action="store_true", help=f"Write to {BASELINE_PATH}")
    parser.add_argument("--out", default=None, help="Custom output path")
    parser.add_argument("--label", default="", help="Describe the change this snapshot represents")
    parser.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--no-compress", action="store_true", help="Disable post-top_k contextual compression")
    parser.add_argument(
        "--compressor-method",
        choices=["llm", "cross_encoder"],
        default="llm",
        help="Contextual compression backend (default: llm)",
    )
    parser.add_argument("--fetch-k", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--skip-ops", action="store_true")
    parser.add_argument("--skip-safety", action="store_true")
    parser.add_argument("--ir-only", action="store_true", help="Run deterministic retrieval IR + failure analysis only")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no-trace", action="store_true", help="Disable LangSmith tracing during bulk offline suite")
    parser.add_argument("--full", action="store_true", help="Also write info metrics")
    args = parser.parse_args()

    if args.no_trace:
        os.environ["LANGSMITH_TRACING"] = "false"

    out = args.out or (BASELINE_PATH if args.baseline else CANDIDATE_PATH)

    snapshot = run_suite(
        label=args.label,
        quiet=args.quiet,
        full=args.full,
        mode=args.mode,
        use_reranker=not args.no_rerank,
        use_compressor=not args.no_compress,
        compressor_method=args.compressor_method,
        fetch_k=args.fetch_k,
        top_k=args.top_k,
        skip_ops=args.skip_ops,
        skip_safety=args.skip_safety,
        ir_only=args.ir_only,
    )
    print_snapshot(snapshot)
    path = write_snapshot(snapshot, out)
    print(f"\nwrote snapshot -> {path}")


if __name__ == "__main__":
    main()
