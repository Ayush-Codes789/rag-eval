"""
src/app.py — Streamlit chat UI for the QASPER Hybrid RAG + DeepEval Workbench.

Run from the PROJECT ROOT:
    uv run streamlit run src/app.py
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.generator import is_abstention
from src.rag_pipeline import RagPipeline

st.set_page_config(page_title="QASPER Research QA", page_icon="📄", layout="centered")


@st.cache_resource(show_spinner="Loading QASPER hybrid retriever and cross-encoder…")
def get_pipeline(
    fetch_k: int,
    top_k: int,
    mode: str,
    use_reranker: bool,
    use_compressor: bool,
    compressor_method: str,
) -> RagPipeline:
    return RagPipeline(
        fetch_k=fetch_k,
        top_k=top_k,
        mode=mode,
        use_reranker=use_reranker,
        use_compressor=use_compressor,
        compressor_method=compressor_method,
    )


with st.sidebar:
    st.header("Retrieval settings")
    mode = st.selectbox(
        "Retriever mode",
        options=["hybrid", "dense", "bm25"],
        index=0,
        help="hybrid = BM25 + Chroma Dense fused with Reciprocal Rank Fusion (RRF).",
    )
    use_reranker = st.toggle(
        "Cross-encoder reranker",
        value=True,
        help="Rerank top fetch_k candidates with ms-marco-MiniLM-L-6-v2.",
    )
    use_compressor = st.toggle(
        "Contextual compressor",
        value=True,
        help="Extract only query-relevant verbatim sentences after top_k reranking.",
    )
    compressor_method = st.selectbox(
        "Compressor backend",
        options=["llm", "cross_encoder"],
        index=0,
        disabled=not use_compressor,
        help="llm = gpt-4o-mini JSON index extraction; cross_encoder = local zero-API extractor.",
    )
    fetch_k = st.slider(
        "fetch_k — candidate chunks before reranking",
        min_value=5,
        max_value=30,
        value=15,
    )
    top_k = st.slider(
        "top_k — chunks kept for generation",
        min_value=1,
        max_value=10,
        value=5,
    )
    if top_k > fetch_k:
        st.warning("top_k is larger than fetch_k — you'll get at most fetch_k chunks.")

    st.divider()
    show_context = st.toggle("Show retrieved context & citations", value=True)
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(
        "Answers are grounded strictly in the curated `allenai/qasper` papers in `data/`. "
        "When evidence is missing, the assistant abstains."
    )


st.title("📄 QASPER Research Paper Assistant")
st.caption(
    "Hybrid RAG (BM25 + Dense + RRF + Cross-Encoder Rerank + Contextual Compression) with inline citations, "
    "refusal guardrails, and LangSmith tracing."
)

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_context(context: list[str], citations: list[dict] | None = None, latency: float | None = None) -> None:
    label = f"📚 {len(context)} retrieved chunk{'s' if len(context) != 1 else ''}"
    if latency is not None:
        label += f" · {latency:.2f}s"
    with st.expander(label):
        for i, chunk in enumerate(context, start=1):
            meta_tag = ""
            if citations and i - 1 < len(citations):
                c = citations[i - 1]
                meta_tag = f" — `{c.get('paper_id', '')} | {c.get('section', '')}`"
            st.markdown(f"**Chunk {i}**{meta_tag}")
            st.text(chunk)
            if i != len(context):
                st.divider()


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and show_context and message.get("context"):
            render_context(message["context"], message.get("citations"), message.get("latency"))


query = st.chat_input("e.g. In Sentence-BERT, what evaluation metric is used for STS tasks?")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        try:
            rag = get_pipeline(fetch_k, top_k, mode, use_reranker, use_compressor, compressor_method)
            with st.spinner("Retrieving, reranking, compressing, and generating…"):
                started = time.perf_counter()
                result = rag.invoke(query)
                latency = time.perf_counter() - started
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")
            st.session_state.messages.pop()
        else:
            answer = result["answer"]
            context = result["context"]
            citations = result.get("citations", [])
            st.markdown(answer)
            if is_abstention(answer):
                st.info("The assistant abstained — insufficient evidence in the retrieved QASPER papers.")
            if show_context:
                render_context(context, citations, latency)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "context": context,
                    "citations": citations,
                    "latency": latency,
                }
            )
