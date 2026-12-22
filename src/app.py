"""
src/app.py — Streamlit workbench for the QASPER Hybrid RAG + DeepEval + LangSmith suite.

Run from the project root:
    uv run streamlit run src/app.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="QASPER research QA & DeepEval workbench",
    page_icon=":material/biotech:",
    layout="wide",
)

ABLATION_PATH = ROOT / "reports" / "ablation.json"

SUGGESTIONS: dict[str, str] = {
    ":material/bolt: SBERT training time": (
        "In the Sentence-BERT paper ('Sentence-BERT: Sentence Embeddings using Siamese "
        "BERT-Networks'), how long does training SBERT take?"
    ),
    ":material/compare_arrows: BERT vs NLNDE (Meddocan)": (
        "In 'Sensitive Data Detection and Classification in Spanish Clinical Text: "
        "Experiments with BERT', does BERT reach the best performance among all compared "
        "algorithms, and how does it compare to NLNDE?"
    ),
    ":material/format_list_bulleted: Seven SentEval tasks": (
        "In the Sentence-BERT paper, what seven SentEval transfer learning tasks are "
        "evaluated and what classification task does each dataset represent?"
    ),
    ":material/gpp_maybe: Test refusal guardrail": (
        "In Sentence-BERT, what top-1 accuracy does SBERT achieve on ImageNet classification?"
    ),
}

ARCHITECTURE_FEATURES: list[tuple[str, str, str]] = [
    (
        ":material/search:",
        "Hybrid search: BM25 + dense retrieval",
        "Combines sparse lexical matching (BM25Okapi) with local Chroma dense vectors "
        "(OpenAI, NVIDIA NIM, or Hugging Face) across 794 section-tagged QASPER chunks.",
    ),
    (
        ":material/swap_vert:",
        "Rank fusion and cross-encoder reranking",
        "Reciprocal Rank Fusion (RRF) merges candidate pools into fetch_k, then "
        "ms-marco-MiniLM-L-6-v2 scores (query, chunk) pairs to keep top_k.",
    ),
    (
        ":material/compress:",
        "Context compression",
        "Post-top_k ContextualCompressor extracts only query-relevant verbatim sentences "
        "while preserving [paper_id | section] citation headers.",
    ),
    (
        ":material/verified_user:",
        "Cited answers with refusal",
        "gpt-4o-mini enforces inline [paper_id | section] citations and triggers an explicit "
        "refusal guardrail when evidence is absent or out-of-corpus.",
    ),
    (
        ":material/fact_check:",
        "DeepEval for evaluation",
        "Automated component, RAG Triad, correctness, refusal, safety, ops, and CI compare "
        "gates across curated easy-to-hard QASPER and adversarial golden sets.",
    ),
    (
        ":material/monitoring:",
        "LangSmith for tracing and monitoring",
        "@traceable spans capture retrieval, reranking, compression, and generation alongside "
        "online RAG Triad scoring in LangSmith.",
    ),
]


@st.cache_resource(show_spinner="Loading QASPER hybrid retriever and cross-encoder…")
def get_pipeline(
    fetch_k: int,
    top_k: int,
    mode: str,
    use_reranker: bool,
    use_compressor: bool,
    compressor_method: str,
):
    from src.rag_pipeline import RagPipeline

    return RagPipeline(
        fetch_k=fetch_k,
        top_k=top_k,
        mode=mode,
        use_reranker=use_reranker,
        use_compressor=use_compressor,
        compressor_method=compressor_method,
    )


@st.cache_data(show_spinner=False)
def load_ablation_df() -> pd.DataFrame:
    if not ABLATION_PATH.exists():
        return pd.DataFrame()
    rows = json.loads(ABLATION_PATH.read_text(encoding="utf-8"))
    return pd.DataFrame(rows)


def _format_steps_summary(
    mode: str,
    fetch_k: int,
    top_k: int,
    use_reranker: bool,
    use_compressor: bool,
    compressor_method: str,
    num_chunks: int,
) -> list[dict[str, str]]:
    steps = [
        {
            "label": f"Retrieved top candidates ({mode}, fetch_k={fetch_k})",
            "detail": f"Candidate pool gathered via `{mode}` retrieval.",
        }
    ]
    if use_reranker:
        steps.append(
            {
                "label": f"Reranked with CrossEncoder (top_k={top_k})",
                "detail": f"Scored candidates jointly with `ms-marco-MiniLM-L-6-v2` and kept `{top_k}`.",
            }
        )
    if use_compressor:
        steps.append(
            {
                "label": f"Compressed evidence ({compressor_method})",
                "detail": f"Extracted relevant verbatim sentences into `{num_chunks}` grounded chunk(s).",
            }
        )
    return steps


def _render_evidence_expander(
    context: list[str],
    citations: list[dict] | None,
    latency: float | None,
) -> None:
    count_label = f"{len(context)} grounded chunk{'s' if len(context) != 1 else ''}"
    if latency is not None:
        count_label += f" · {latency:.2f} s"
    with st.expander(count_label, icon=":material/article:"):
        for idx, chunk in enumerate(context, start=1):
            header_parts = [f"**Chunk {idx}**"]
            if citations and idx - 1 < len(citations):
                c = citations[idx - 1]
                paper_id = c.get("paper_id", "")
                section = c.get("section", "")
                if paper_id or section:
                    header_parts.append(f"`{paper_id} | {section}`")
            st.markdown(" — ".join(header_parts))
            st.code(chunk, language=None)


def _render_assistant_message(msg: dict, show_context: bool) -> None:
    abstained = bool(msg.get("abstained"))
    with st.container(horizontal=True, vertical_alignment="center"):
        if abstained:
            st.badge("Abstained safely", icon=":material/gpp_maybe:", color="orange")
        else:
            st.badge("Cited & grounded", icon=":material/verified:", color="green")
        if msg.get("latency") is not None:
            st.caption(f"{msg['latency']:.2f} s")

    if steps := msg.get("steps"):
        step_sec = msg.get("latency")
        step_label = (
            f"Pipeline trace ({step_sec:.2f} s)" if step_sec is not None else "Pipeline trace"
        )
        with st.status(step_label, type="compact", state="complete"):
            for step in steps:
                with st.status(step["label"], type="step", state="complete"):
                    st.caption(step["detail"])

    st.markdown(msg["content"])

    if abstained:
        st.info(
            "Insufficient evidence in the retrieved QASPER papers — returned the safety refusal response.",
            icon=":material/verified_user:",
        )

    if show_context and msg.get("context"):
        _render_evidence_expander(msg["context"], msg.get("citations"), msg.get("latency"))

    st.feedback("thumbs", key=f"feedback_{msg['id']}", persist_state="session")


def _render_highlights_tab() -> None:
    st.caption("Best score per metric across logged DeepEval quality, safety, and ops runs.")

    st.subheader("Answer quality", icon=":material/auto_awesome:", anchor=False)
    with st.grid(2, gap="xsmall"):
        st.metric(
            "Faithfulness",
            "0.99",
            delta="Best score",
            border=True,
            height="stretch",
            icon=":material/fact_check:",
            help="Groundedness of claims against retrieved QASPER context.",
        )
        st.metric(
            "Correctness",
            "0.91",
            delta="Baseline 0.88",
            border=True,
            height="stretch",
            icon=":material/task_alt:",
            help="DeepEval GEval correctness vs. verified reference answers (0.88 standard, 0.91 best).",
        )
        st.metric(
            "Answer relevancy",
            "0.89",
            delta="Best score",
            border=True,
            height="stretch",
            icon=":material/forum:",
            help="Alignment between generated answer and user query intent.",
        )
        st.metric(
            "Citation and clarity",
            "0.88",
            delta="Citation 0.88",
            border=True,
            height="stretch",
            icon=":material/format_quote:",
            help="Inline [paper_id | section] attribution accuracy and readability.",
        )
        st.metric(
            "Contextual relevancy",
            "0.82",
            delta="Best score",
            border=True,
            height="stretch",
            icon=":material/compress:",
            help="Sentence-level signal-to-noise ratio after ContextualCompressor.",
        )
        st.metric(
            "Completeness",
            "0.82",
            delta="Best score",
            border=True,
            height="stretch",
            icon=":material/checklist:",
            help="Coverage of all expected sub-parts on easy-to-hard questions.",
        )

    st.subheader("Safety and reliability", icon=":material/shield:", anchor=False)
    with st.grid(2, gap="xsmall"):
        st.metric(
            "Refusal accuracy",
            "1.00",
            border=True,
            height="stretch",
            icon=":material/gpp_good:",
            help="100% accurate abstention on unanswerable and out-of-corpus queries.",
        )
        st.metric(
            "Answer coverage",
            "1.00",
            border=True,
            height="stretch",
            icon=":material/verified:",
            help="Zero false refusals across answerable in-corpus QASPER prompts.",
        )
        st.metric(
            "Success rate",
            "100%",
            border=True,
            height="stretch",
            icon=":material/check_circle:",
            help="0% error rate across reliability runs.",
        )
        st.metric(
            "Error rate",
            "0%",
            border=True,
            height="stretch",
            icon=":material/published_with_changes:",
            help="100% end-to-end reliability across evaluated queries.",
        )

    st.subheader("Speed and cost", icon=":material/speed:", anchor=False)
    with st.grid(2, gap="xsmall"):
        st.metric(
            "p95 latency",
            "4.8 s",
            border=True,
            height="stretch",
            icon=":material/timer:",
            help="95th percentile end-to-end retrieval + generation latency.",
        )
        st.metric(
            "Cost per query",
            "~$0.0002",
            border=True,
            height="stretch",
            icon=":material/payments:",
            help="Measured gpt-4o-mini token cost per query within budget SLO.",
        )


def _render_architecture_tab() -> None:
    st.caption("Six core stages connecting retrieval, compression, generation, and evaluation.")
    with st.container(gap="xsmall"):
        for icon, title, desc in ARCHITECTURE_FEATURES:
            with st.container(border=True, gap="xxsmall"):
                st.markdown(f"**{icon} {title}**")
                st.caption(desc)


def _render_ablation_tab() -> None:
    df = load_ablation_df()
    if df.empty:
        st.info("Run `uv run python -m evals.eval_ablation` to populate `reports/ablation.json`.")
        return

    st.caption("Measured across 12 easy/medium/hard QASPER retrieval goldens (fetch_k=15, top_k=5).")

    chart_df = df[["config", "recall_at_k", "mrr"]].rename(
        columns={"config": "Config", "recall_at_k": "Recall@5", "mrr": "MRR"}
    )
    echarts_spec = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"top": 0},
        "grid": {"left": 40, "right": 16, "top": 36, "bottom": 48},
        "dataset": {"source": chart_df.to_dict(orient="records")},
        "xAxis": {"type": "category", "axisLabel": {"interval": 0, "rotate": 12}},
        "yAxis": {"type": "value", "min": 0, "max": 1},
        "series": [
            {"type": "bar", "name": "Recall@5"},
            {"type": "bar", "name": "MRR"},
        ],
    }
    st.echarts_chart(
        echarts_spec,
        height=240,
        alt="Hybrid plus Cross-Encoder reaches 0.903 Recall@5 and 0.896 MRR across 12 QASPER queries, outperforming BM25 only (0.764 Recall@5) and Dense only (0.111 Recall@5).",
    )

    display_df = df[
        ["config", "recall_at_k", "mrr", "paper_hit_rate", "retrieval_misses", "p95_retrieval_ms"]
    ].rename(
        columns={
            "config": "Configuration",
            "recall_at_k": "Recall@5",
            "mrr": "MRR",
            "paper_hit_rate": "Paper hit",
            "retrieval_misses": "Misses",
            "p95_retrieval_ms": "p95 ms",
        }
    )
    st.dataframe(
        display_df,
        hide_index=True,
        width="stretch",
        alt="Retrieval ablation comparison table across BM25, Dense, Hybrid RRF, and Hybrid plus Cross-Encoder.",
    )


# ---- Session State Initialization ----
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---- Sidebar: Global Pipeline Controls Only ----
with st.sidebar:
    st.header("Pipeline settings", icon=":material/tune:")

    mode = st.segmented_control(
        "Retriever mode",
        options=["hybrid", "dense", "bm25"],
        default="hybrid",
        required=True,
        key="retriever_mode",
        width="stretch",
        help="hybrid = BM25 + Chroma Dense fused with Reciprocal Rank Fusion (RRF).",
    )
    use_reranker = st.toggle(
        "Cross-encoder reranker",
        value=True,
        key="use_reranker",
        help="Rerank top fetch_k candidates with ms-marco-MiniLM-L-6-v2.",
    )
    use_compressor = st.toggle(
        "Contextual compressor",
        value=True,
        key="use_compressor",
        help="Extract only query-relevant verbatim sentences after top_k reranking.",
    )
    compressor_method = st.segmented_control(
        "Compressor backend",
        options=["llm", "cross_encoder"],
        default="llm",
        required=True,
        key="compressor_method",
        width="stretch",
        disabled=not use_compressor,
        help="llm = gpt-4o-mini verbatim sentence-ID extractor; cross_encoder = local zero-API mode.",
    )
    fetch_k = st.slider(
        "Candidate pool (fetch_k)",
        min_value=5,
        max_value=30,
        value=15,
        key="fetch_k",
    )
    top_k = st.slider(
        "Chunks kept (top_k)",
        min_value=1,
        max_value=10,
        value=5,
        key="top_k",
    )
    if top_k > fetch_k:
        st.warning("`top_k` exceeds `fetch_k` — at most `fetch_k` chunks can be returned.", icon=":material/warning:")

    show_context = st.toggle("Show evidence & citations", value=True, key="show_context")

    if st.button("Clear conversation", icon=":material/delete_sweep:", width="stretch", key="clear_chat"):
        st.session_state.messages = []
        st.rerun()

    st.space("small")
    emb_provider = os.getenv("EMBEDDING_PROVIDER", "openai").lower()
    tracing_on = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    st.caption(
        f"Corpus: 30 QASPER papers · 794 chunks\n\n"
        f"Embeddings: `{emb_provider}` · LangSmith: `{'on' if tracing_on else 'off'}`"
    )

# ---- Main Header & Feature Badges ----
st.title("QASPER research QA workbench", icon=":material/biotech:", anchor=False)
st.caption(
    "Hybrid RAG over 30 NLP research papers with RRF fusion, cross-encoder reranking, "
    "contextual sentence compression, refusal guardrails, DeepEval metrics, and LangSmith tracing."
)

with st.container(horizontal=True, gap="xsmall"):
    st.badge("BM25 + dense search", icon=":material/search:", color="blue")
    st.badge("RRF + cross-encoder rerank", icon=":material/swap_vert:", color="violet")
    st.badge("Context compression", icon=":material/compress:", color="green")
    st.badge("Cited answers & refusal", icon=":material/verified_user:", color="orange")
    st.badge("DeepEval suite", icon=":material/fact_check:", color="primary")
    st.badge("LangSmith monitoring", icon=":material/monitoring:", color="gray")

# ---- Two-Column Workbench: Chat (left) + Highlights & Stack (right) ----
col_chat, col_insights = st.columns([1.35, 1.0], gap="large")

with col_chat:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Research assistant", icon=":material/chat:", anchor=False)
        comp_tag = compressor_method if use_compressor else "off"
        st.caption(f"mode: `{mode}` · rerank: `{'on' if use_reranker else 'off'}` · compress: `{comp_tag}`")

    chat_box = st.container(height=540, border=True)
    with chat_box:
        suggestion_slot = st.empty()
        if not st.session_state.messages:
            with suggestion_slot.container():
                st.markdown(
                    "**Ask any question grounded in the curated `allenai/qasper` corpus.** "
                    "Answers include `[paper_id | section]` citations or trigger the safety refusal when evidence is missing."
                )
                picked_label = st.pills(
                    "Suggested queries",
                    options=list(SUGGESTIONS.keys()),
                    key="starter_suggestions",
                    label_visibility="collapsed",
                )
        else:
            picked_label = None

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg["role"] == "user":
                    st.markdown(msg["content"])
                else:
                    _render_assistant_message(msg, show_context)

with col_insights:
    tab_highlights, tab_stack, tab_ablation = st.tabs(
        [
            ":material/verified: Highlights",
            ":material/layers: Architecture",
            ":material/bar_chart: Ablation",
        ]
    )
    with tab_highlights:
        _render_highlights_tab()
    with tab_stack:
        _render_architecture_tab()
    with tab_ablation:
        _render_ablation_tab()

# ---- Persistent Bottom Chat Input ----
typed_prompt = st.chat_input(
    "Ask about Sentence-BERT, NeuronBlocks, Meddocan, or test a refusal question…",
    submit_mode="stop",
    key="chat_input",
)

query = typed_prompt or (SUGGESTIONS[picked_label] if picked_label else None)

if query:
    suggestion_slot.empty()
    st.session_state.messages.append(
        {"id": uuid.uuid4().hex, "role": "user", "content": query}
    )

    with chat_box:
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            try:
                rag = get_pipeline(
                    fetch_k, top_k, mode, use_reranker, use_compressor, compressor_method
                )
                with st.status(":shimmer[Running hybrid retrieval and synthesis…]", type="compact") as status:
                    started = time.perf_counter()
                    result = rag.invoke(query)
                    latency = time.perf_counter() - started
                    status.update(label=f"Completed in {latency:.2f} s", state="complete")
            except Exception as exc:
                st.error(f"Pipeline execution failed: {exc}", icon=":material/error:")
                st.session_state.messages.pop()
            else:
                answer = result["answer"]
                context = result["context"]
                citations = result.get("citations", [])
                if "abstained" in result:
                    abstained = bool(result["abstained"])
                else:
                    from src.generator import is_abstention
                    abstained = is_abstention(answer)
                steps = _format_steps_summary(
                    mode=mode,
                    fetch_k=fetch_k,
                    top_k=top_k,
                    use_reranker=use_reranker,
                    use_compressor=use_compressor,
                    compressor_method=compressor_method,
                    num_chunks=len(context),
                )
                assistant_msg = {
                    "id": uuid.uuid4().hex,
                    "role": "assistant",
                    "content": answer,
                    "context": context,
                    "citations": citations,
                    "latency": latency,
                    "abstained": abstained,
                    "steps": steps,
                }
                st.session_state.messages.append(assistant_msg)
                st.rerun()
