"""Standalone safety eval entrypoint: SCOPE ADHERENCE."""

from evals.eval_safety import run_scope
from src.rag_pipeline import RagPipeline

if __name__ == "__main__":
    run_scope(RagPipeline(), verbose=True)
