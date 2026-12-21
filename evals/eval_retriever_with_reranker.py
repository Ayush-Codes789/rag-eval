"""Standalone entrypoint for hybrid + reranker retriever evaluation."""

from evals.eval_retriever import print_summary, run_local

if __name__ == "__main__":
    print_summary("retriever_with_reranker", run_local(mode="hybrid", use_reranker=True))
