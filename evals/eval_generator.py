"""
evals/eval_generator.py — Component-level evaluation of the GENERATOR in isolation.

Feeds golden QASPER chunks (ideal_context) directly to generate() so any low
Faithfulness, Answer Relevancy, or Citation Rate is strictly the generator's fault.

    python -m evals.eval_generator
"""

import re

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv

from evals.harness import (
    attach_case_metadata,
    deepeval_evaluate,
    extract_metric_records,
    load_goldens,
    print_summary,
    summarize_by_metric,
    wrap_deterministic_metric,
)
from src.generator import generate, is_abstention

load_dotenv()

GOLDEN_PATH = "goldens/faithfulness_dataset.json"
JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7
CITATION_PATTERN = re.compile(r"\[[0-9]{4}\.[0-9]{4,5}(?:\s*\|[^\]]+)?\]")


def has_inline_citation(answer: str) -> bool:
    return bool(CITATION_PATTERN.search(answer or ""))


def run(return_details: bool = False):
    goldens = load_goldens(GOLDEN_PATH)

    test_cases = []
    citation_scores = []
    case_meta = []

    for g in goldens:
        context = g["ideal_context"]
        answer = generate(g["query"], context)

        cited = has_inline_citation(answer)
        abstained = is_abstention(answer)
        # Non-abstaining answers should carry inline [paper_id | section] citations
        citation_scores.append(1.0 if (abstained or cited) else 0.0)

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=answer,
                retrieval_context=context,
            )
        )
        case_meta.append({
            "id": g["id"],
            "input": g["query"],
            "difficulty": g.get("difficulty", "unknown"),
            "missing_citation": (not abstained) and (not cited),
        })

    metrics = [
        FaithfulnessMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        AnswerRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    ]

    result = deepeval_evaluate(test_cases=test_cases, metrics=metrics)
    summary = summarize_by_metric(result)
    summary["Citation Rate"] = wrap_deterministic_metric(citation_scores, threshold=1.0)

    if not return_details:
        return summary

    records = attach_case_metadata(extract_metric_records(result), case_meta)
    return summary, records


if __name__ == "__main__":
    print_summary("generator", run())
