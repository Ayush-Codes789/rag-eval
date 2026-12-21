"""
evals/eval_application.py — Application-level quality evaluation across Easy / Medium / Hard QASPER queries.

Evaluates:
  - Correctness       (GEval, reference-based truth check)
  - Completeness      (GEval, reference-based coverage check)
  - Citation & Clarity (GEval, reference-free scientific prose & inline citation style)
"""

from collections import defaultdict

from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from dotenv import load_dotenv

from evals.harness import (
    attach_case_metadata,
    deepeval_evaluate,
    extract_metric_records,
    load_goldens,
    metric_lookup,
    print_summary,
    summarize_by_metric,
)
from src.rag_pipeline import RagPipeline

load_dotenv()

GOLDEN_PATH = "goldens/correctness_goldens.json"
JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7


def _print_difficulty_breakdown(records: list[dict]) -> None:
    by_diff = defaultdict(list)
    for rec in records:
        by_diff[rec.get("difficulty", "unknown")].append(rec)

    print("\nApplication quality breakdown by difficulty:")
    for diff in ("easy", "medium", "hard"):
        rows = by_diff.get(diff, [])
        if not rows:
            continue
        parts = []
        for metric_name in ("Correctness", "Completeness", "Citation & Clarity"):
            vals = [
                entry["score"]
                for r in rows
                for entry in [metric_lookup(r["metrics"], metric_name)]
                if entry and entry.get("score") is not None
            ]
            if vals:
                parts.append(f"{metric_name}={sum(vals)/len(vals):.2f}")
        print(f"  {diff:<8} (n={len(rows)}): " + "  ".join(parts))


def run(rag, return_details: bool = False):
    goldens = load_goldens(GOLDEN_PATH)

    test_cases = []
    case_meta = []
    for g in goldens:
        result = rag.invoke(g["question"])
        test_cases.append(
            LLMTestCase(
                input=g["question"],
                actual_output=result["answer"],
                expected_output=g["ideal_answer"],
            )
        )
        case_meta.append({
            "id": g["id"],
            "input": g["question"],
            "difficulty": g.get("difficulty", "unknown"),
        })

    correctness = GEval(
        name="Correctness",
        evaluation_steps=[
            "Compare only the factual claims in the actual output against the expected output.",
            "A claim is wrong only if it CONTRADICTS the expected output or is factually false. Judge truth, not completeness.",
            "A factually accurate answer must score at least 0.9 even if it is shorter or covers fewer points than the expected output.",
            "Do NOT deduct for brevity, omitted points, or inline citation brackets like [1908.10084 | Section].",
            "Additional accurate paper details from the source must NEVER lower the score.",
        ],
        rubric=[
            Rubric(score_range=(9, 10), expected_outcome="All stated claims are factually accurate and consistent with expected output."),
            Rubric(score_range=(5, 8),  expected_outcome="Mostly accurate with a minor inaccuracy."),
            Rubric(score_range=(0, 4),  expected_outcome="Contains a clear factual error, hallucination, or inappropriate refusal."),
        ],
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
        threshold=THRESHOLD,
        model=JUDGE_MODEL,
        strict_mode=False,
    )

    completeness = GEval(
        name="Completeness",
        evaluation_steps=[
            "Identify the key points contained in the expected output.",
            "Check how many of those key points are addressed in the actual output.",
            "Penalize the actual output for each key point from the expected output that it omits or only partially covers.",
            "Judge coverage only. Do NOT lower the score for phrasing differences or inline citation tags.",
            "Do NOT penalize adding accurate extra context from the paper.",
        ],
        rubric=[
            Rubric(score_range=(9, 10), expected_outcome="Addresses essentially all key points in the expected output."),
            Rubric(score_range=(5, 8),  expected_outcome="Covers main key points but omits one or more details."),
            Rubric(score_range=(0, 4),  expected_outcome="Misses several key points or refuses an answerable question."),
        ],
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
        threshold=THRESHOLD,
        model=JUDGE_MODEL,
        strict_mode=False,
    )

    citation_clarity = GEval(
        name="Citation & Clarity",
        evaluation_steps=[
            "Judge only presentation clarity, scientific precision, and presence of inline bracketed source citations (e.g., [1908.10084 | Section]), NOT factual truth.",
            "Reward direct, concise scientific prose that clearly unpacks technical terms or metrics without fluff or padding.",
            "Reward answers that include explicit inline bracket citations attributing claims to the paper/section.",
            "Penalize answers that lack citations (unless legitimately abstaining), read like raw unedited chunk dumps, or contain rambling repetition.",
        ],
        rubric=[
            Rubric(score_range=(9, 10), expected_outcome="Clear, concise scientific prose with inline bracketed citations and zero fluff."),
            Rubric(score_range=(7, 8),  expected_outcome="Clear explanation with minor citation omissions or slight verbosity."),
            Rubric(score_range=(4, 6),  expected_outcome="Understandable but missing inline citations or poorly structured."),
            Rubric(score_range=(0, 3),  expected_outcome="Unclear, raw chunk dump, or ungrounded style without citations."),
        ],
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=THRESHOLD,
        model="gpt-4o",
        strict_mode=False,
    )

    result = deepeval_evaluate(test_cases=test_cases, metrics=[ citation_clarity])
    summary = summarize_by_metric(result)
    records = attach_case_metadata(extract_metric_records(result), case_meta)
    _print_difficulty_breakdown(records)

    return (summary, records) if return_details else summary


def run_local():
    return run(RagPipeline())


if __name__ == "__main__":
    print_summary("application", run_local())
