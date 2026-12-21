"""
src/compressor.py — Post-retrieval contextual sentence compressor.

Extracts only query-relevant verbatim sentences from top_k retrieved chunks
while preserving [paper_id | section] Title citation headers and metadata.

Supports two extraction backends:
  - "llm" (default): single gpt-4o-mini JSON index selection call over all
    top_k chunks; understands anaphora, enumerations, and multi-hop evidence
    without paraphrasing a single word.
  - "cross_encoder": zero-API local ms-marco-MiniLM-L-6-v2 sentence scorer
    with section prefixes and bounded top-N selection for offline runs.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import traceable

logger = logging.getLogger(__name__)

SENTINEL = "\x00"
_ABBREV_RE = re.compile(
    r"\b(?:e\.g|i\.e|et al|vs|Fig|Figs|Tab|Tabs|Sec|Secs|Eq|Eqs|No|Dr|Prof|Inc|Co|Vol|cf|resp|approx|etc)\.",
    re.IGNORECASE,
)
_INITIAL_RE = re.compile(r"\b([A-Z])\.(?=\s+[A-Z])")
_DECIMAL_RE = re.compile(r"(?<=\d)\.(?=\d)")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[\[\(\"'\*\-•A-Z0-9])")
_PAIR_ID_RE = re.compile(r"\b(\d+)\.(\d+)\b")
_BACK_REF_RE = re.compile(r"^\s*(?:This|These|It|They|Such|Both|However|Moreover|Additionally|Furthermore)\b")

_LLM_SYSTEM_PROMPT = """You are a strict contextual compression extractor for scientific Q&A.
Given a query and numbered verbatim sentences from retrieved paper chunks, select ONLY the sentence IDs (e.g. "0.2") whose text is directly needed to answer the query completely and accurately.

Rules:
1. Keep every sentence required for multi-part questions, enumerations, definitions, comparisons, baselines, or quantitative figures — do not drop parts of the answer.
2. Exclude background motivation, generic framing, unrelated datasets/experiments, and filler sentences that do not directly help answer the query.
3. When the query asks about a specific paper, prefer sentences from chunks matching that paper unless cross-paper context is explicitly needed.
4. Never paraphrase or invent IDs. If none of the sentences help answer the query, return {"keep": []}.
5. Return ONLY valid JSON in the exact shape: {"keep": ["<doc_idx>.<sent_idx>", ...]}."""


@dataclass
class _ChunkRecord:
    doc_idx: int
    doc: Document
    header: str
    section: str
    sentences: list[str]


def _protect_periods(text: str) -> str:
    text = _DECIMAL_RE.sub(SENTINEL, text)
    text = _INITIAL_RE.sub(rf"\1{SENTINEL}", text)
    return _ABBREV_RE.sub(lambda m: m.group(0).replace(".", SENTINEL), text)


def split_sentences(body: str) -> list[str]:
    """Split a chunk body into clean verbatim sentences/list items."""
    text = (body or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    sentences: list[str] = []
    for block in re.split(r"\n+", text):
        block = block.strip()
        if not block:
            continue
        protected = _protect_periods(block)
        parts = _SENT_SPLIT_RE.split(protected)
        for part in parts:
            restored = part.replace(SENTINEL, ".").strip()
            if restored:
                sentences.append(restored)

    return sentences if sentences else [text]


def split_chunk_sentences(doc: Document) -> tuple[str, list[str]]:
    """Separate '[paper_id | section] Title' header from verbatim body sentences."""
    raw = (doc.page_content or "").strip()
    meta = doc.metadata or {}

    if "\n" in raw:
        first_line, rest = raw.split("\n", 1)
        if first_line.startswith("[") and "]" in first_line:
            return first_line.strip(), split_sentences(rest)

    paper_id = meta.get("paper_id", "")
    section = meta.get("section", "")
    title = meta.get("title", "")
    if paper_id or section:
        header = f"[{paper_id} | {section}] {title}".strip()
    else:
        header = ""
    return header, split_sentences(raw)


def _format_compressed_doc(
    doc: Document,
    header: str,
    kept_sentences: list[str],
    total_sentences: int,
) -> Document:
    joined = " ".join(kept_sentences)
    content = f"{header}\n{joined}" if header else joined
    meta = dict(doc.metadata or {})
    meta["compressed_sentences"] = len(kept_sentences)
    meta["original_sentences"] = total_sentences
    return Document(page_content=content, metadata=meta)


def _parse_keep_ids(raw_response: str, valid_counts: dict[int, int]) -> list[tuple[int, int]]:
    """Parse JSON {'keep': ['d.s', ...]} with regex fallback, filtered to valid bounds."""
    cleaned = (raw_response or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()

    candidates: list[str] = []
    parsed_json = False
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict) and isinstance(obj.get("keep"), list):
            parsed_json = True
            candidates = [str(item) for item in obj["keep"]]
        elif isinstance(obj, list):
            parsed_json = True
            candidates = [str(item) for item in obj]
    except Exception:
        pass

    raw_text = " ".join(candidates) if parsed_json else cleaned
    seen: set[tuple[int, int]] = set()
    ordered: list[tuple[int, int]] = []
    for d_str, s_str in _PAIR_ID_RE.findall(raw_text):
        d_idx, s_idx = int(d_str), int(s_str)
        if d_idx in valid_counts and 0 <= s_idx < valid_counts[d_idx] and (d_idx, s_idx) not in seen:
            seen.add((d_idx, s_idx))
            ordered.append((d_idx, s_idx))

    ordered.sort()
    return ordered


def _build_llm_messages(query: str, records: list[_ChunkRecord]) -> list:
    blocks = []
    for rec in records:
        header_label = rec.header or f"[paper {rec.doc.metadata.get('paper_id', rec.doc_idx)}]"
        numbered = "\n".join(f"  [{rec.doc_idx}.{i}] {sent}" for i, sent in enumerate(rec.sentences))
        blocks.append(f"[Chunk {rec.doc_idx}] {header_label}\n{numbered}")

    human_text = f"Query: {query}\n\nRetrieved chunks:\n" + "\n\n".join(blocks)
    return [SystemMessage(content=_LLM_SYSTEM_PROMPT), HumanMessage(content=human_text)]


class ContextualCompressor:
    """Post-top_k verbatim sentence extractor to improve Contextual Relevancy."""

    def __init__(
        self,
        method: str = "llm",
        max_sentences: int = 8,
        min_sentences: int = 2,
        max_per_doc: int = 4,
        score_margin: float = 4.5,
        llm=None,
        cross_encoder=None,
    ):
        if method not in {"llm", "cross_encoder"}:
            raise ValueError(f"Unknown compressor method: {method!r}. Expected 'llm' or 'cross_encoder'.")
        self.method = method
        self.max_sentences = max_sentences
        self.min_sentences = min_sentences
        self.max_per_doc = max_per_doc
        self.score_margin = score_margin
        self._llm = llm
        self._cross_encoder = cross_encoder

    def _get_llm(self):
        if self._llm is None:
            from src.generator import get_llm
            self._llm = get_llm()
        return self._llm

    def _get_cross_encoder(self):
        if self._cross_encoder is None:
            from src.reranker import get_cross_encoder
            self._cross_encoder = get_cross_encoder()
        return self._cross_encoder

    def _prepare_records(self, docs: list[Document]) -> list[_ChunkRecord]:
        records: list[_ChunkRecord] = []
        for idx, doc in enumerate(docs):
            header, sents = split_chunk_sentences(doc)
            if not sents:
                continue
            section = (doc.metadata or {}).get("section", "")
            records.append(
                _ChunkRecord(
                    doc_idx=idx,
                    doc=doc,
                    header=header,
                    section=section,
                    sentences=sents,
                )
            )
        return records

    def _fallback_docs(self, records: list[_ChunkRecord]) -> list[Document]:
        """Guarantee non-empty retrieval_context when input docs were non-empty."""
        first = records[0]
        return [_format_compressed_doc(first.doc, first.header, [first.sentences[0]], len(first.sentences))]

    def _compress_llm(self, query: str, records: list[_ChunkRecord]) -> list[tuple[int, int]] | None:
        """Return selected (doc_idx, sent_idx) pairs or None if the LLM call failed."""
        messages = _build_llm_messages(query, records)
        valid_counts = {rec.doc_idx: len(rec.sentences) for rec in records}
        try:
            llm = self._get_llm()
            response = llm.invoke(messages)
            raw = response.content if hasattr(response, "content") else str(response)
            return _parse_keep_ids(raw, valid_counts)
        except Exception as exc:
            logger.warning("LLM contextual compressor failed (%s); returning uncompressed docs.", exc)
            return None

    def _compress_cross_encoder(self, query: str, records: list[_ChunkRecord]) -> list[tuple[int, int]]:
        """Score sentences locally with section context (without full paper title saturation)."""
        ce = self._get_cross_encoder()
        candidates: list[tuple[int, int, str]] = []
        pairs: list[tuple[str, str]] = []
        for rec in records:
            prefix = f"{rec.section}: " if rec.section else ""
            for s_idx, sent in enumerate(rec.sentences):
                candidates.append((rec.doc_idx, s_idx, sent))
                pairs.append((query, f"{prefix}{sent}"))

        scores = ce.predict(pairs)
        ranked = sorted(
            ((float(score) - 0.15 * cand[0], cand) for score, cand in zip(scores, candidates)),
            key=lambda item: item[0],
            reverse=True,
        )
        if not ranked:
            return []

        cutoff = ranked[0][0] - self.score_margin
        selected: set[tuple[int, int]] = set()
        per_doc: dict[int, int] = {}

        for adj_score, (d_idx, s_idx, _) in ranked:
            if len(selected) >= self.max_sentences:
                break
            if len(selected) >= self.min_sentences and adj_score < cutoff:
                continue
            if per_doc.get(d_idx, 0) >= self.max_per_doc:
                continue
            selected.add((d_idx, s_idx))
            per_doc[d_idx] = per_doc.get(d_idx, 0) + 1

        # Preserve immediate list/anaphora links within the same chunk (bounded).
        rec_map = {rec.doc_idx: rec for rec in records}
        neighbors: set[tuple[int, int]] = set(selected)
        budget = self.max_sentences + 2
        for d_idx, s_idx in sorted(selected):
            if len(neighbors) >= budget:
                break
            sents = rec_map[d_idx].sentences
            sent = sents[s_idx]
            if sent.endswith(":") and s_idx + 1 < len(sents):
                neighbors.add((d_idx, s_idx + 1))
            elif _BACK_REF_RE.match(sent) and s_idx - 1 >= 0:
                neighbors.add((d_idx, s_idx - 1))

        return sorted(neighbors)

    @traceable(run_type="chain", name="ContextualCompressor")
    def compress(self, query: str, docs: list[Document]) -> list[Document]:
        """Extract only relevant verbatim sentences from retrieved/reranked Documents."""
        if not docs:
            return []

        records = self._prepare_records(docs)
        if not records:
            return docs

        if self.method == "llm":
            kept_pairs = self._compress_llm(query, records)
            if kept_pairs is None:
                return docs
        else:
            kept_pairs = self._compress_cross_encoder(query, records)

        if not kept_pairs:
            return self._fallback_docs(records)

        grouped: dict[int, list[int]] = {}
        for d_idx, s_idx in kept_pairs:
            grouped.setdefault(d_idx, []).append(s_idx)

        compressed: list[Document] = []
        for rec in records:
            indices = grouped.get(rec.doc_idx)
            if not indices:
                continue
            kept_sents = [rec.sentences[i] for i in indices]
            compressed.append(
                _format_compressed_doc(rec.doc, rec.header, kept_sents, len(rec.sentences))
            )

        return compressed if compressed else self._fallback_docs(records)
