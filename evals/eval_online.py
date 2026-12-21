"""
evals/eval_online.py — Online LangSmith trace evaluator using DeepEval RAG Triad.

Polls root RagPipeline traces from LangSmith, scores missing triad metrics
(faithfulness, answer_relevancy, contextual_relevancy), and posts feedback back
to LangSmith.
"""

import os
import time

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

PROJECT = os.getenv("LANGSMITH_PROJECT", "qasper-rag-eval")
JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7
SAMPLE_RATE = 1.0
POLL_SECONDS = 60

_client = None


def get_client() -> Client:
    global _client
    if _client is None:
        _client = Client()
    return _client


def _sampled(run):
    return hash(str(run.id)) % 100 < SAMPLE_RATE * 100


def _existing_keys(run):
    fb = get_client().list_feedback(run_ids=[run.id])
    return {f.key for f in fb}


def score_recent_traces():
    """Score recent RagPipeline LangSmith traces with missing RAG triad feedback."""
    client = get_client()
    runs = client.list_runs(
        project_name=PROJECT,
        is_root=True,
        run_type="chain",
    )

    for run in runs:
        if not _sampled(run):
            continue

        outputs = run.outputs or {}
        answer = outputs.get("answer")
        context = outputs.get("context")
        query = (run.inputs or {}).get("query", "")

        if not answer or not context:
            continue

        already = _existing_keys(run)
        jobs = [
            (
                "faithfulness",
                FaithfulnessMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
                dict(input=query, actual_output=answer, retrieval_context=context),
            ),
            (
                "answer_relevancy",
                AnswerRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
                dict(input=query, actual_output=answer),
            ),
            (
                "contextual_relevancy",
                ContextualRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
                dict(input=query, actual_output=answer, retrieval_context=context),
            ),
        ]

        for key, metric, tc_kwargs in jobs:
            if key in already:
                continue
            try:
                metric.measure(LLMTestCase(**tc_kwargs))
                client.create_feedback(
                    run_id=run.id,
                    key=key,
                    score=metric.score,
                    comment=metric.reason,
                )
            except Exception as e:
                print(f"[{key}] failed on run {run.id}: {e}")


if __name__ == "__main__":
    while True:
        score_recent_traces()
        time.sleep(POLL_SECONDS)
