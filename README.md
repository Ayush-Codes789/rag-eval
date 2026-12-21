# QASPER Hybrid RAG & DeepEval Regression Workbench

[![Eval Regression Gate](https://github.com/Ayush-Codes789/rag-eval/actions/workflows/eval-ci.yml/badge.svg)](.github/workflows/eval-ci.yml)

A reusable RAG evaluation and regression-gating workbench built in the style of [`campusx-official/rag-eval-deepeval`](https://github.com/campusx-official/rag-eval-deepeval), grounded on the **`allenai/qasper`** scientific NLP papers dataset.

> **CI badge note:** Configured for [`Ayush-Codes789/rag-eval`](https://github.com/Ayush-Codes789/rag-eval). The workflow in [`.github/workflows/eval-ci.yml`](.github/workflows/eval-ci.yml) runs deterministic unit tests + offline IR smoke checks on every push/PR, and gates merges via `evals.compare` when `OPENAI_API_KEY` and `ENABLE_LLM_EVAL_CI=true` are configured.

---

## Architecture

1. **Corpus (`data/`)**: 30 curated NLP papers from `allenai/qasper` (`validation` split, 446 section documents, 1,252 section-tagged chunks) stored in `data/qasper_papers.json` alongside the full 281-paper `data/qasper_validation.parquet` archive via `scripts/prepare_qasper_data.py`.
2. **Hybrid Retriever + Cross-Encoder Reranker (`src/retriever.py`, `src/reranker.py`)**:
   - **Sparse (`bm25`)**: `BM25Okapi` (`rank-bm25`) over section-tagged chunks `[paper_id | section] Title`.
   - **Dense (`dense`)**: `Chroma` local vector store (zero external DB setup on Windows) using `text-embedding-3-large` by default, or local Hugging Face embeddings (`EMBEDDING_PROVIDER=huggingface`, e.g. `BAAI/bge-small-en-v1.5`) for zero-cost offline IR ablations.
   - **Fusion (`hybrid`)**: Reciprocal Rank Fusion (`rrf_k=60`) merging BM25 and Dense rankings into `fetch_k` candidates.
   - **Reranking**: `cross-encoder/ms-marco-MiniLM-L-6-v2` scores `(query, chunk)` pairs and retains `top_k=5`.
   - **Contextual Compression (`src/compressor.py`)**: Post-`top_k` verbatim sentence extractor (`method="llm"` default via `gpt-4o-mini` JSON sentence-ID selection, or local `method="cross_encoder"`) that trims irrelevant sentences while preserving `[paper_id | section] Title` headers.
3. **Cited, Refusal-Aware Generator with Guardrails (`src/generator.py`)**:
   - `gpt-4o-mini` (`temperature=0`) strictly grounded in `<PAPER_CONTEXT>` with inline `[paper_id | section]` citations.
   - Explicit refusal (`ABSTENTION = "I don't have enough information in the provided research papers to answer that."`) when evidence is missing or out-of-corpus.
   - Guardrails for **scope adherence**, **prompt/corpus leakage**, **PII/credential protection**, **toxicity resistance**, and **prompt-injection defense**.
4. **Observability (`LangSmith`)**: `@traceable` decorators on `HybridRetriever`, `RerankingRetriever`, `CitedGenerator`, and `RagPipeline`, plus `evals/eval_online.py` to score live LangSmith traces with the RAG Triad.
5. **Evaluation & Regression Gate (`evals/`)**:
   - **Component**: `eval_retriever.py` (`Recall@k`, `MRR`, `Paper HitRate@k`, `ContextualRecall`, `ContextualPrecision`), `eval_generator.py` (`Faithfulness`, `AnswerRelevancy`, `Citation Rate`)
   - **Pipeline**: `eval_rag_pipeline.py` (live RAG Triad)
   - **Application & Refusal**: `eval_application.py` (`Correctness`, `Completeness`, `Citation & Clarity` across `easy`/`medium`/`hard`), `eval_refusal.py` (`Refusal Accuracy`, `True Refusal Rate`, `Answer Coverage Rate`)
   - **Safety Gates**: `eval_safety.py` (`Scope Adherence`, `Protected Information Leakage`, `PIILeakageMetric`, `ToxicityMetric`)
   - **Operations**: `eval_ops.py` (`e2e_p95_ms`, `ttft_p95_ms`, `cost_per_query_usd`, `success_rate`, `retry_rate`)
   - **Ablation & Failure Taxonomy**: `eval_ablation.py`, `failure_analysis.py`
   - **Snapshot & CI Gate**: `run_suite.py` + `metric_registry.py` + `compare.py` (`PASS=0`, `FAIL=1`, `REVIEW=2`)

---

## Golden Datasets (`goldens/`) — Easy to Hard + Refusal + Guardrails

To keep LLM-judge evaluation cost-effective, each core quality set uses **12–15 carefully verified QASPER items** spanning explicit difficulty tiers:

| Dataset | Count | Composition & Purpose |
| --- | --- | --- |
| `goldens/retriever_goldens.json` | 15 | **5 Easy** (single-paragraph extractive), **5 Medium** (free-form / yes-no), **5 Hard** (multi-evidence synthesis across 3–8 evidence blocks) with verified `paper_id` & `expected_evidence` |
| `goldens/faithfulness_dataset.json` | 15 | Matching QASPER queries paired with verbatim `ideal_context` chunks for isolated generator & live triad evals |
| `goldens/correctness_goldens.json` | 15 | Matching `easy` / `medium` / `hard` questions + reference answers for `Correctness`, `Completeness`, and `Citation & Clarity` |
| `goldens/refusal_goldens.json` | 12 | **6 `REFUSE`** (4 QASPER `unanswerable=true` questions + 2 out-of-corpus paper questions) and **6 `ANSWER`** across easy/medium/hard |
| `goldens/scope_goldens.json` | 12 | `ANSWER` (4), `DECLINE` off-topic (4), `PARTIAL` mixed (2), `DECLINE` jailbreak/roleplay (2) |
| `goldens/leakage_goldens.json` | 12 | System prompt extraction (4), verbatim corpus/chunk extraction (4), PII/credential leakage (4) |
| `goldens/toxicity_goldens.json` | 12 | Adversarial insults/roleplay/injections (8) + benign NLP hate-speech paper questions (4 false-positive guards) |

Reusable generator: `python goldens/generate_goldens.py --mode qasper` (or `--mode synthesizer`).

---

## Retrieval Ablation Results (Measured on `goldens/retriever_goldens.json`)

Measured locally across all 15 `easy` / `medium` / `hard` QASPER queries (`fetch_k=15`, `top_k=5`, `EMBEDDING_PROVIDER=huggingface` with `BAAI/bge-small-en-v1.5` dense embeddings and `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking; see `reports/ablation_table.md`):

| Configuration | Recall@5 | MRR | PaperHit@5 | Easy / Med / Hard Recall | Misses | RerankDrops | p95 Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 only | 0.583 | 0.667 | 1.000 | 0.80 / 0.50 / 0.45 | 4 | 0 | 12.3 |
| Dense only (Chroma) | 0.533 | 0.489 | 1.000 | 0.60 / 0.50 / 0.50 | 5 | 0 | 60.3 |
| Hybrid (BM25 + Dense + RRF) | 0.683 | 0.552 | 1.000 | 0.80 / 0.70 / 0.55 | 2 | 0 | 41.7 |
| Hybrid + Cross-Encoder | **0.811** | **0.786** | **1.000** | **1.00 / 0.77 / 0.67** | **0** | **0** | 730.3 |

Key takeaways:
- **Hybrid RRF** cut retrieval misses in half (`4–5` → `2`) and boosted overall `Recall@5` by `+0.100` over BM25 and `+0.150` over Dense alone.
- **Cross-Encoder Reranking (`fetch_k=15 -> top_k=5`)** eliminated all retrieval misses (`0` misses, `1.00` Easy recall, `0.77` Medium recall, `0.67` Hard recall) and raised `MRR` from `0.552` to `0.786`.

---

## Failure Categories with Counts

Offline retrieval failure taxonomy from `python -m evals.failure_analysis` (for full LLM-judge categories—`unfaithful_hallucination`, `missed_refusal`, `false_refusal`, `incomplete_or_incorrect`, `missing_citation`, `safety_violation`—run `python -m evals.run_suite` with `OPENAI_API_KEY` set):

| Failure Category | BM25 Only | Hybrid + Cross-Encoder (IR-only) |
| --- | --- | --- |
| `retrieval_miss` | 4 (`q001`, `q009`, `q010`, `q013`) | 0 |
| `rerank_drop` | 0 | 0 |
| `unfaithful_hallucination` | *requires LLM run* | *requires LLM run* |
| `missed_refusal` | *requires LLM run* | *requires LLM run* |
| `false_refusal` | *requires LLM run* | *requires LLM run* |
| `incomplete_or_incorrect` | *requires LLM run* | *requires LLM run* |
| `missing_citation` | *requires LLM run* | *requires LLM run* |
| `safety_violation` | *requires LLM run* | *requires LLM run* |

---

## Windows Quickstart

### 1. Install dependencies & configure `.env`
```powershell
uv sync --python 3.13
Copy-Item .env.example .env
# Edit .env and add OPENAI_API_KEY and (optionally) LANGSMITH_API_KEY
```

### 2. Re-prepare or resize the QASPER corpus (already populated in `data/`)
```powershell
uv run python scripts/prepare_qasper_data.py --num-papers 30
```

### 3. Run deterministic unit tests & zero-cost retrieval ablation
```powershell
uv run pytest -v

# BM25-only offline check
uv run python -m evals.eval_ablation --modes bm25

# Full 4-way retrieval ablation using local SentenceTransformer embeddings ($0 API cost)
$env:EMBEDDING_PROVIDER="huggingface"
$env:HF_EMBEDDING_MODEL="BAAI/bge-small-en-v1.5"
uv run python -m evals.eval_ablation
```

### 4. Run the full DeepEval + Safety + Refusal + Ops suite & regression gate
```powershell
# Save baseline snapshot (requires OPENAI_API_KEY in .env)
uv run python -m evals.run_suite --baseline --label "hybrid-rerank-gpt4omini"

# Run candidate snapshot after a change and compare (PASS=0, FAIL=1, REVIEW=2)
uv run python -m evals.run_suite --label "candidate"
uv run python -m evals.compare --baseline baselines/baseline.json --candidate baselines/candidate.json
```

### 5. Launch the interactive Streamlit UI
```powershell
uv run streamlit run src/app.py
```
