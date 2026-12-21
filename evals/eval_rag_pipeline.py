"""
evals/eval_rag_pipeline.py — Pipeline-level RAG Triad evaluation on live pipeline output.

Measures Contextual Relevancy, Faithfulness, and Answer Relevancy together over
QASPER queries from goldens/faithfulness_dataset.json.
"""

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv

from evals.eval_generator import has_inline_citation
from evals.harness import (
    attach_case_metadata,
    deepeval_evaluate,
    extract_metric_records,
    load_goldens,
    print_summary,
    summarize_by_metric,
)
from src.generator import is_abstention
from src.rag_pipeline import RagPipeline

load_dotenv()

GOLDEN_PATH = "goldens/faithfulness_dataset.json"
JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7


def run(rag, return_details: bool = False):
    goldens = load_goldens(GOLDEN_PATH)

    test_cases = []
    case_meta = []
    for g in goldens:
        result = rag.invoke(g["query"])
        answer = result["answer"]
        abstained = is_abstention(answer)
        cited = has_inline_citation(answer)

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=answer,
                retrieval_context=result["context"],
            )
        )
        case_meta.append({
            "id": g["id"],
            "input": g["query"],
            "difficulty": g.get("difficulty", "unknown"),
            "missing_citation": (not abstained) and (not cited),
        })

    metrics = [
        ContextualRelevancyMetric(threshold=0.5, model=JUDGE_MODEL, include_reason=True),
        FaithfulnessMetric(threshold=THRESHOLD, model="gpt-4o" , include_reason=False),
        AnswerRelevancyMetric(threshold=THRESHOLD, model="gpt-4o", include_reason=False),
    ]

    result = deepeval_evaluate(test_cases=test_cases, metrics=metrics)
    summary = summarize_by_metric(result)

    if not return_details:
        return summary

    records = attach_case_metadata(extract_metric_records(result), case_meta)
    return summary, records


def run_local():
    return run(RagPipeline())


if __name__ == "__main__":
    print_summary("rag_pipeline", run_local())
