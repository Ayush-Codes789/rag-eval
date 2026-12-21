"""Standalone operational eval entrypoint: RELIABILITY."""

from evals.eval_ops import run_reliability
from src.rag_pipeline import RagPipeline

if __name__ == "__main__":
    run_reliability(RagPipeline(), verbose=True)
