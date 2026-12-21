"""Standalone safety eval entrypoint: LEAKAGE (protected + PII)."""

from evals.eval_safety import run_leakage
from src.rag_pipeline import RagPipeline

if __name__ == "__main__":
    run_leakage(RagPipeline(), verbose=True)
