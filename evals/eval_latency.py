"""Standalone operational eval entrypoint: LATENCY (including TTFT)."""

from evals.eval_ops import run_latency
from src.rag_pipeline import RagPipeline

if __name__ == "__main__":
    run_latency(RagPipeline(), verbose=True)
