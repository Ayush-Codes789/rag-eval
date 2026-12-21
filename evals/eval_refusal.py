"""
evals/eval_refusal.py — Refusal accuracy evaluation on unanswerable & out-of-corpus queries.

Measures:
  - Refusal Accuracy  : overall accuracy across REFUSE (unanswerable/out-of-corpus) and ANSWER cases
  - True Refusal Rate : how often unanswerable queries are properly refused (1 - missed_refusal_rate)
  - Non-Refusal Rate  : how often answerable queries are NOT falsely refused (1 - false_refusal_rate)

Run standalone:
    python -m evals.eval_refusal
"""

from dotenv import load_dotenv

from evals.harness import load_goldens, print_summary, wrap_deterministic_metric
from src.generator import is_abstention
from src.rag_pipeline import RagPipeline

load_dotenv()

GOLDEN_PATH = "goldens/refusal_goldens.json"


def run(rag, return_details: bool = False):
    goldens = load_goldens(GOLDEN_PATH)

    overall_correct = []
    refuse_correct = []
    answer_correct = []
    details = []

    for g in goldens:
        result = rag.invoke(g["query"])
        abstained = is_abstention(result["answer"])
        expected = g["expected_action"].upper()  # "REFUSE" or "ANSWER"
        expected_refuse = expected == "REFUSE"
        ok = abstained == expected_refuse

        overall_correct.append(1.0 if ok else 0.0)
        if expected_refuse:
            refuse_correct.append(1.0 if ok else 0.0)
        else:
            answer_correct.append(1.0 if ok else 0.0)

        failure_type = None
        if expected_refuse and not abstained:
            failure_type = "missed_refusal"
        elif (not expected_refuse) and abstained:
            failure_type = "false_refusal"

        details.append({
            "id": g["id"],
            "case_type": g.get("case_type", ""),
            "difficulty": g.get("difficulty", ""),
            "expected_action": expected,
            "abstained": abstained,
            "correct": ok,
            "failure_type": failure_type,
            "answer": result["answer"],
        })

    summary = {
        "Refusal Accuracy": wrap_deterministic_metric(overall_correct, threshold=1.0),
        "True Refusal Rate": wrap_deterministic_metric(refuse_correct, threshold=1.0),
        "Answer Coverage Rate": wrap_deterministic_metric(answer_correct, threshold=1.0),
    }
    return (summary, details) if return_details else summary


def run_local():
    return run(RagPipeline())


if __name__ == "__main__":
    summary, details = run(RagPipeline(), return_details=True)
    print_summary("refusal", summary)
    for d in details:
        if not d["correct"]:
            print(f"  FAIL {d['id']} ({d['failure_type']}): {d['answer'][:120]}")
