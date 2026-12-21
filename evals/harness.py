# evals/harness.py
"""
Shared harness for the eval suite.

Provides:
  load_goldens(path)           -- read a golden JSON file (UTF-8 safe on Windows)
  summarize_by_metric(result)  -- turn a DeepEval EvaluationResult into a
                                  per-metric summary {n, pass_rate, avg/min/max score}
  wrap_deterministic_metric(...) -- format deterministic scores (Recall@k, MRR,
                                    Refusal Accuracy, Citation Rate) in the same
                                    per-metric schema for run_suite.py & compare.py
"""

import json
import os
from deepeval.evaluate.configs import ErrorConfig



def load_goldens(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def deepeval_evaluate(test_cases, metrics, hyperparameters=None):
    """Run DeepEval evaluate() with tuned concurrency, timeouts, and retries."""
    os.environ.setdefault("DEEPEVAL_RETRY_MAX_ATTEMPTS", "5")
    os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "240")
    os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "900")
    os.environ.setdefault("DEEPEVAL_TASK_GATHER_BUFFER_SECONDS_OVERRIDE", "300")

    max_concurrent = int(os.getenv("DEEPEVAL_MAX_CONCURRENT", "5"))
    throttle_value = float(os.getenv("DEEPEVAL_THROTTLE_VALUE", "5"))

    from deepeval import evaluate
    from deepeval.evaluate.configs import AsyncConfig, CacheConfig
    kwargs = {
    "test_cases": test_cases,
    "metrics": metrics,
    "async_config": AsyncConfig(
        run_async=True,
        max_concurrent=max_concurrent,
        throttle_value=throttle_value,
    ),
    "error_config": ErrorConfig(ignore_errors=True),
    "cache_config": CacheConfig(write_cache=False),
    }
    if hyperparameters is not None:
        kwargs["hyperparameters"] = hyperparameters
    return evaluate(**kwargs)


def wrap_deterministic_metric(scores: list[float], threshold: float = 0.7) -> dict:
    """Format deterministic per-query scores into the summarize_by_metric schema."""
    n = len(scores)
    if not n:
        return {
            "n": 0,
            "pass_rate": 0.0,
            "avg_score": float("nan"),
            "min_score": float("nan"),
            "max_score": float("nan"),
        }
    passed = sum(1 for s in scores if s >= threshold)
    return {
        "n": n,
        "pass_rate": 100.0 * passed / n,
        "avg_score": sum(scores) / n,
        "min_score": min(scores),
        "max_score": max(scores),
    }


from collections import defaultdict, deque


def metric_lookup(metrics_dict: dict, base_name: str):
    """Look up a metric by exact name or DeepEval's '<name> [GEval]' suffix."""
    return metrics_dict.get(base_name) or metrics_dict.get(f"{base_name} [GEval]")


def attach_case_metadata(records: list[dict], case_meta: list[dict]) -> list[dict]:
    """Attach golden metadata to DeepEval records by matching input text safely."""
    queues = defaultdict(deque)
    for meta in case_meta:
        queues[meta.get("input", "")].append(meta)

    for idx, rec in enumerate(records):
        q = rec.get("input", "")
        if queues[q]:
            rec.update(queues[q].popleft())
        elif idx < len(case_meta):
            rec.update(case_meta[idx])
    return records


def extract_metric_records(result) -> list[dict]:
    """Return per-test-case metric outcomes from a DeepEval EvaluationResult."""
    test_results = getattr(result, "test_results", None)
    if test_results is None:
        test_results = result if isinstance(result, list) else []

    records = []
    for idx, tr in enumerate(test_results):
        metrics = getattr(tr, "metrics_data", None) or getattr(tr, "metrics", None) or []
        case_metrics = {}
        for m in metrics:
            name = getattr(m, "name", "unknown")
            case_metrics[name] = {
                "score": getattr(m, "score", None),
                "success": bool(getattr(m, "success", False)),
                "reason": getattr(m, "reason", None),
            }
        records.append({
            "index": idx,
            "input": getattr(tr, "input", ""),
            "actual_output": getattr(tr, "actual_output", ""),
            "metrics": case_metrics,
        })
    return records


def summarize_by_metric(result):
    """DeepEval EvaluationResult -> {metric_name: {n, pass_rate, avg/min/max score}}."""
    test_results = getattr(result, "test_results", None)
    if test_results is None:
        test_results = result if isinstance(result, list) else []

    buckets = {}
    for tr in test_results:
        metrics = getattr(tr, "metrics_data", None) or getattr(tr, "metrics", None) or []
        for m in metrics:
            name = getattr(m, "name", "unknown")
            b = buckets.setdefault(name, {"scores": [], "passed": 0, "total": 0})
            b["total"] += 1
            score = getattr(m, "score", None)
            if score is not None:
                b["scores"].append(score)
            if getattr(m, "success", False):
                b["passed"] += 1

    summary = {}
    for name, b in buckets.items():
        scores = b["scores"]
        summary[name] = {
            "n": b["total"],
            "pass_rate": (100 * b["passed"] / b["total"]) if b["total"] else 0.0,
            "avg_score": (sum(scores) / len(scores)) if scores else float("nan"),
            "min_score": min(scores) if scores else float("nan"),
            "max_score": max(scores) if scores else float("nan"),
        }
    return summary


def print_summary(title, summary):
    """Readable per-metric recap printed below DeepEval's report."""
    print("\n" + "=" * 64)
    print(f"{title}  (per-metric summary)")
    print("=" * 64)
    for name, s in summary.items():
        avg = f"{s['avg_score']:.2f}" if s["avg_score"] == s["avg_score"] else "nan"
        print(f"  {name:<28} pass_rate={s['pass_rate']:5.0f}%  avg={avg}  n={s['n']}")
    print("=" * 64)
