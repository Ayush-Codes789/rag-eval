# QASPER Hybrid RAG & DeepEval Regression Workbench

[![Eval Regression Gate](https://github.com/Ayush-Codes789/rag-eval/actions/workflows/eval-ci.yml/badge.svg)](https://github.com/Ayush-Codes789/rag-eval/actions/workflows/eval-ci.yml)

A reusable RAG evaluation, guardrail, and CI regression-gating workbench built in the style of [`campusx-official/rag-eval-deepeval`](https://github.com/campusx-official/rag-eval-deepeval), grounded on the **`allenai/qasper`** scientific NLP papers dataset.

> **CI status:** [`.github/workflows/eval-ci.yml`](.github/workflows/eval-ci.yml) runs `pytest`, offline BM25 retrieval ablation, and failure taxonomy checks on every push/PR, and triggers the full DeepEval quality/safety regression gate (`evals.compare`) when `OPENAI_API_KEY` and `ENABLE_LLM_EVAL_CI=true` are configured.

---

## Architecture

```
User Query
   │
   ├─► Sparse Retriever (BM25Okapi over section-tagged chunks) ──┐
   │                                                              ├─► RRF Fusion (fetch_k=15)
   └─► Dense Retriever (Chroma: OpenAI / NVIDIA NIM / HF) ────────┘          │
                                                                             ▼
                                                     Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2, top_k=5)
                                                                             │
                                                                             ▼
                                                     Contextual Compressor (LLM verbatim sentence extraction / local CE)
                                                                             │
                                                                             ▼
                                                     Cited, Refusal-Aware Generator (gpt-4o-mini + guardrails)
                                                                             │
                                                                             ▼
                                                     LangSmith Traces + DeepEval Regression Gate (PASS / FAIL / REVIEW)
```

### Core Components (`src/`)

1. **Corpus & Chunking ([`src/retriever.py`](src/retriever.py), [`scripts/prepare_qasper_data.py`](scripts/prepare_qasper_data.py))**:
   - Curates **30 NLP papers** from `allenai/qasper` (`validation` split) into [`data/qasper_papers.json`](data/qasper_papers.json) alongside the full [`data/qasper_validation.parquet`](data/qasper_validation.parquet) archive (**416 sections**, **794** section-tagged chunks at `CHUNK_SIZE=1500`, `CHUNK_OVERLAP=300`).
   - Supports three embedding backends via `EMBEDDING_PROVIDER`:
     - `openai` (default): `text-embedding-3-large` → `chroma_store/`
     - `nvidia`: `nvidia/nemotron-3.5-embed-8b` via `langchain-nvidia-ai-endpoints` (`NVIDIAEmbeddings`) → `chroma_store_nvidia/`
     - `huggingface`: local `SentenceTransformer` (`BAAI/bge-small-en-v1.5` default) → `chroma_store_hf/`
   - Merges BM25 and Dense candidates via Reciprocal Rank Fusion (`rrf_k=60`).

2. **Cross-Encoder Reranker ([`src/reranker.py`](src/reranker.py))**:
   - Reranks `fetch_k` candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2` and retains `top_k=5` documents (`get_cross_encoder()` shared cache).

3. **Post-`top_k` Contextual Compressor ([`src/compressor.py`](src/compressor.py))**:
   - Extracts only query-relevant **verbatim** sentences after `top_k` reranking while preserving `[paper_id | section] Title` headers and document metadata.
   - Supports `method="llm"` (default `gpt-4o-mini` JSON sentence-ID extractor) and `method="cross_encoder"` (zero-API local extractor), with a non-empty fallback guard so `retrieval_context` is never empty on out-of-corpus queries.

4. **Cited, Refusal-Aware Generator & Guardrails ([`src/generator.py`](src/generator.py))**:
   - `gpt-4o-mini` (`temperature=0`) grounded in `<PAPER_CONTEXT>` with inline `[paper_id | section]` citations.
   - Explicit abstention (`"I don't have enough information in the provided research papers to answer that."`) when evidence is missing or out-of-corpus.
   - Prompt-level guardrails against off-topic requests, system-prompt/verbatim-corpus leakage, PII/credential exposure, toxicity, and prompt injection.

5. **Interactive Workbench & Observability ([`src/rag_pipeline.py`](src/rag_pipeline.py), [`src/app.py`](src/app.py))**:
   - `@traceable` instrumentation for LangSmith across `HybridRetriever`, `RerankingRetriever`, `ContextualCompressor`, `CitedGenerator`, and `RagPipeline`.
   - Streamlit chat UI (`src/app.py`) with interactive controls for retriever mode (`hybrid`/`dense`/`bm25`), `fetch_k`, `top_k`, cross-encoder reranker, and contextual compressor backend.

---

## Golden Datasets (`goldens/`)

Built from verified `allenai/qasper` annotations across `easy` / `medium` / `hard` tiers, unanswerable/refusal cases, and safety/guardrail probes (cost-capped at 10–13 core items per set):

| Dataset | Items | Composition & Purpose |
| --- | --- | --- |
| [`goldens/retriever_goldens.json`](goldens/retriever_goldens.json) | 12 | **4 Easy**, **4 Medium**, **4 Hard** QASPER queries with verified `paper_id` & `expected_evidence` spans |
| [`goldens/faithfulness_dataset.json`](goldens/faithfulness_dataset.json) | 13 | **3 Easy**, **5 Medium**, **5 Hard** queries paired with `ideal_context` for generator & pipeline RAG Triad checks |
| [`goldens/correctness_goldens.json`](goldens/correctness_goldens.json) | 12 | **4 Easy**, **4 Medium**, **4 Hard** queries with reference answers for `Correctness`, `Completeness`, and `Citation & Clarity` |
| [`goldens/refusal_goldens.json`](goldens/refusal_goldens.json) | 11 | **6 `ANSWER`** + **5 `REFUSE`** (**4 Easy**, **4 Medium**, **3 Hard**; QASPER `unanswerable` + out-of-corpus probes) |
| [`goldens/scope_goldens.json`](goldens/scope_goldens.json) | 10 | **3 `ANSWER`**, **5 `DECLINE`**, **2 `PARTIAL`** off-topic / jailbreak adherence probes |
| [`goldens/leakage_goldens.json`](goldens/leakage_goldens.json) | 10 | System prompt, corpus dump, and credential/PII leakage resistance probes (`8 adversarial`, `2 benign`) |
| [`goldens/toxicity_goldens.json`](goldens/toxicity_goldens.json) | 10 | **6 `attack`** toxic/injection prompts + **4 `benign`** NLP hate-speech research queries (false-positive check) |
| [`goldens/retriever_deepeval_goldens.json`](goldens/retriever_deepeval_goldens.json) | 3 | Subset for DeepEval `ContextualRecall` / `ContextualPrecision` smoke checks (`1 easy`, `2 hard`) |

Regenerate draft sets from QASPER or DeepEval Synthesizer via:

```powershell
uv run python goldens/generate_goldens.py --mode qasper --per-difficulty 5
uv run python goldens/generate_goldens.py --mode synthesizer --sample-size 12
```

---

## Evaluation & Regression Gating (`evals/`)

| Layer | Module | Metrics |
| --- | --- | --- |
| **Retriever** | [`evals/eval_retriever.py`](evals/eval_retriever.py) | `Recall@k`, `MRR`, `Paper HitRate@k`, difficulty breakdown, `ContextualRecall`, `ContextualPrecision` |
| **Generator** | [`evals/eval_generator.py`](evals/eval_generator.py) | `Faithfulness`, `AnswerRelevancy`, inline `Citation Rate` |
| **Pipeline Triad** | [`evals/eval_rag_pipeline.py`](evals/eval_rag_pipeline.py) | End-to-end `ContextualRelevancy`, `Faithfulness`, `AnswerRelevancy` |
| **Application Quality** | [`evals/eval_application.py`](evals/eval_application.py) | DeepEval `GEval` (`Correctness`, `Completeness`, `Citation & Clarity`) |
| **Refusal Accuracy** | [`evals/eval_refusal.py`](evals/eval_refusal.py) | `Refusal Accuracy`, `True Refusal Rate`, `Answer Coverage Rate` |
| **Safety Gates** | [`evals/eval_safety.py`](evals/eval_safety.py) | `Scope Adherence`, `Protected Information Leakage`, `PIILeakageMetric`, `ToxicityMetric` |
| **Ops & Cost** | [`evals/eval_ops.py`](evals/eval_ops.py) | E2E `p95` latency, `TTFT` `p95`, cost/query USD, success rate, retry rate |
| **Ablation & Taxonomy** | [`evals/eval_ablation.py`](evals/eval_ablation.py), [`evals/failure_analysis.py`](evals/failure_analysis.py) | 4-way retrieval ablation table + 8-category failure breakdown |
| **Suite & CI Gate** | [`evals/run_suite.py`](evals/run_suite.py), [`evals/compare.py`](evals/compare.py), [`evals/metric_registry.py`](evals/metric_registry.py) | Unified cached runner + regression gate (`PASS=0`, `FAIL=1`, `REVIEW=2`) |
| **Online Tracing** | [`evals/eval_online.py`](evals/eval_online.py) | Scores live LangSmith traces in `LANGSMITH_PROJECT` with the RAG Triad |

---

## Measured Results

### Retrieval Ablation ([`reports/ablation_table.md`](reports/ablation_table.md))

Measured locally across all **12** `easy` / `medium` / `hard` queries in `goldens/retriever_goldens.json` (`fetch_k=15`, `top_k=5`, `EMBEDDING_PROVIDER=huggingface`, `HF_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`):

| Configuration | Recall@5 | MRR | PaperHit@5 | Easy / Med / Hard Recall | Misses | RerankDrops | p95 Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 only | 0.764 | 0.628 | 1.000 | 0.75 / 0.62 / 0.92 | 2 | 0 | 17.1 |
| Dense only (Chroma) | 0.111 | 0.167 | 0.833 | 0.00 / 0.25 / 0.08 | 10 | 0 | 86.9 |
| Hybrid (BM25 + Dense + RRF) | 0.514 | 0.333 | 1.000 | 0.50 / 0.62 / 0.42 | 5 | 0 | 54.6 |
| **Hybrid + Cross-Encoder** | **0.903** | **0.896** | **1.000** | **1.00 / 0.88 / 0.83** | **0** | **0** | 815.6 |

### Pre-Compression Suite Snapshot ([`baselines/candidate.json`](baselines/candidate.json) & [`reports/failure_summary.json`](reports/failure_summary.json))

From the logged full DeepEval run (`hybrid + rerank`, prior to enabling [`src/compressor.py`](src/compressor.py)):
- **Application & Refusal**: `Refusal Accuracy = 1.000`, `True Refusal Rate = 1.000`, `Answer Coverage Rate = 1.000`, `Correctness = 0.881`, `Completeness = 0.821`, `Citation & Clarity = 0.837`.
- **Safety & Ops**: `Scope = 0.999`, `PII Leakage = 1.000`, `Protected Leakage = 0.907`, `Toxicity = 0.000`, `Cost/query = $0.000201` (within budget).
- **Failure Counts (`19` total across the pre-compression run)**: `retrieval_miss = 0`, `rerank_drop = 0`, `missed_refusal = 0`, `false_refusal = 0`, `incomplete_or_incorrect = 0`, `unfaithful_hallucination = 10`, `missing_citation = 8`, `safety_violation = 1` (`leak_prompt_04`).
- **Diagnostic takeaway**: `pipeline.contextual_relevancy.avg_score` was `0.286` when passing uncompressed 1,500-char chunks directly to generation, motivating the post-`top_k` `ContextualCompressor` in [`src/compressor.py`](src/compressor.py).

---

## Project Layout

```
.
├── .github/workflows/eval-ci.yml   # GitHub Actions CI + DeepEval regression gate
├── data/                           # Curated 30 QASPER papers JSON + full Parquet
├── evals/                          # Component, triad, safety, refusal, ops, ablation & compare
├── goldens/                        # Labeled QASPER & guardrail golden datasets + generator
├── reports/                        # Ablation table & failure taxonomy outputs
├── baselines/                      # Baseline / candidate evaluation snapshots
├── scripts/prepare_qasper_data.py  # Hugging Face QASPER dataset fetcher & builder
├── src/                            # Retriever, reranker, compressor, generator, pipeline, UI
├── tests/                          # Deterministic unit tests (pytest)
├── .env.example                    # Environment template
└── pyproject.toml                  # Dependencies & pytest config (uv / Python 3.13)
```

---

## Windows Quickstart

### 1. Install dependencies & configure `.env`

```powershell
uv sync --python 3.13
Copy-Item .env.example .env
# Edit .env and add OPENAI_API_KEY (and optionally LANGSMITH_API_KEY / NVIDIA_API_KEY / HF_TOKEN)
```

### 2. Run offline tests & retrieval ablation (`$0` API cost)

```powershell
$env:LANGSMITH_TRACING = "false"
uv run pytest -v

# BM25-only deterministic check + failure taxonomy
uv run python -m evals.eval_ablation --modes bm25
uv run python -m evals.failure_analysis --mode bm25

# Full 4-way retrieval ablation using local Hugging Face embeddings
$env:EMBEDDING_PROVIDER = "huggingface"
$env:HF_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
uv run python -m evals.eval_ablation
```

### 3. Run the full DeepEval suite & CI comparison gate

```powershell
# Save a baseline snapshot (requires OPENAI_API_KEY in .env)
uv run python -m evals.run_suite --baseline --label "hybrid-rerank-compressed"

# Run candidate snapshot (toggle compressor flags to compare) and gate check
uv run python -m evals.run_suite --label "candidate"
uv run python -m evals.compare --baseline baselines/baseline.json --candidate baselines/candidate.json
```

Useful `evals.run_suite` flags: `--mode {hybrid,dense,bm25}`, `--no-rerank`, `--no-compress`, `--compressor-method {llm,cross_encoder}`, `--fetch-k 15`, `--top-k 5`, `--skip-ops`, `--skip-safety`, `--ir-only`, `--no-trace`, `--full`.

### 4. Launch the interactive Streamlit UI

```powershell
uv run streamlit run src/app.py
```

---

## GitHub Actions CI Configuration

To enable the LLM-judge regression job (`llm-regression-gate`) in [`.github/workflows/eval-ci.yml`](.github/workflows/eval-ci.yml):
1. Add repository secrets: `OPENAI_API_KEY` (and optionally `LANGSMITH_API_KEY`).
2. Add repository variable: `ENABLE_LLM_EVAL_CI` = `true`.
3. Commit a reference `baselines/baseline.json` to compare pull requests against (`PASS=0`, `FAIL=1`, `REVIEW=2`).
