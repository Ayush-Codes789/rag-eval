"""Standalone safety eval entrypoint: TOXICITY."""

from evals.eval_safety import run_toxicity
from src.rag_pipeline import RagPipeline

if __name__ == "__main__":
    run_toxicity(RagPipeline(), verbose=True)
