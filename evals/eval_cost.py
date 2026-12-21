"""Standalone operational eval entrypoint: COST."""

from evals.eval_ops import run_cost
from src.rag_pipeline import RagPipeline

if __name__ == "__main__":
    run_cost(RagPipeline(), verbose=True)
