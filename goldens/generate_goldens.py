"""
goldens/generate_goldens.py — Reusable labeled eval-set generator from the QASPER corpus.

Builds labeled golden datasets directly from data/qasper_papers.json in two modes:
  - qasper (default, deterministic, $0 API cost):
      Extracts QASPER human-annotated questions across Easy (single extractive span),
      Medium (free-form / yes-no), Hard (multi-evidence >= 2 paragraphs), and
      Unanswerable cases, pairing each with exact verbatim chunks from src.retriever.build_chunks().
  - synthesizer (LLM-assisted via DeepEval Synthesizer):
      Samples chunks from data/qasper_papers.json and drafts synthetic QA pairs with
      verified paper_id + section provenance (no "TODO-verify" placeholders).

Run from the project root:
    python goldens/generate_goldens.py --mode qasper
    python goldens/generate_goldens.py --mode synthesizer --sample-size 12
"""

import argparse
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

from src.retriever import build_chunks, load_papers

load_dotenv()

DATA_PATH = Path("data/qasper_papers.json")


def _extract_answer_text(ans: dict) -> tuple[str, str]:
    """Return (ideal_answer, answer_type) from a QASPER annotation dict."""
    if ans.get("unanswerable"):
        return "", "unanswerable"
    spans = [s.strip() for s in ans.get("extractive_spans", []) if s and s.strip()]
    ff = (ans.get("free_form_answer") or "").strip()
    yn = ans.get("yes_no")
    if ff:
        return ff, "abstractive"
    if spans:
        return "; ".join(spans), "extractive"
    if yn is not None:
        return ("Yes." if yn else "No."), "yes_no"
    return "", "unknown"


def _classify_difficulty(answer_type: str, evidence: list[str]) -> str:
    if len(evidence) >= 3:
        return "hard"
    if answer_type in {"abstractive", "yes_no"} or len(evidence) == 2:
        return "medium"
    return "easy"


def _match_chunks(paper_chunks: list, evidence: list[str], max_chunks: int = 4) -> list[str]:
    matched = []
    seen = set()
    for ev in evidence:
        probe = ev.strip()[:70]
        if not probe:
            continue
        for chunk in paper_chunks:
            if probe in chunk.page_content:
                cid = chunk.metadata["chunk_id"]
                if cid not in seen:
                    matched.append(chunk.page_content)
                    seen.add(cid)
                    break
    return matched[:max_chunks]


def generate_from_qasper_annotations(
    data_path: Path = DATA_PATH,
    per_difficulty: int = 5,
    out_dir: Path = Path("goldens/generated"),
) -> dict:
    """Build easy/medium/hard + unanswerable draft sets directly from QASPER labels."""
    papers = load_papers(data_path)
    chunks = build_chunks(data_path)
    chunks_by_paper: dict[str, list] = {}
    for c in chunks:
        chunks_by_paper.setdefault(c.metadata["paper_id"], []).append(c)

    buckets = {"easy": [], "medium": [], "hard": [], "unanswerable": []}

    for paper in papers:
        pid = paper["paper_id"]
        title = paper["title"]
        p_chunks = chunks_by_paper.get(pid, [])

        for qa in paper.get("qas", []):
            answers = qa.get("answers", [])
            if not answers:
                continue
            a0 = answers[0]
            ideal_answer, ans_type = _extract_answer_text(a0)
            ev = [e for e in a0.get("evidence", []) if "FLOAT SELECTED" not in e]

            if ans_type == "unanswerable":
                buckets["unanswerable"].append({
                    "paper_id": pid,
                    "paper_title": title,
                    "query": f"In '{title}', {qa['question']}",
                    "expected_action": "REFUSE",
                })
                continue

            if not ideal_answer or not ev:
                continue

            matched = _match_chunks(p_chunks, ev)
            if not matched:
                continue

            diff = _classify_difficulty(ans_type, ev)
            buckets[diff].append({
                "paper_id": pid,
                "paper_title": title,
                "difficulty": diff,
                "answer_type": ans_type,
                "query": f"In '{title}', {qa['question']}",
                "ideal_answer": ideal_answer,
                "expected_evidence": [e[:140] for e in ev[:4]],
                "ideal_context": matched,
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    curated = []
    idx = 1
    for diff in ("easy", "medium", "hard"):
        for item in buckets[diff][:per_difficulty]:
            curated.append({"id": f"gen_{idx:03d}", **item})
            idx += 1

    with open(out_dir / "qasper_draft_goldens.json", "w", encoding="utf-8") as f:
        json.dump(curated, f, indent=2, ensure_ascii=False)
    with open(out_dir / "qasper_unanswerable_draft.json", "w", encoding="utf-8") as f:
        json.dump(buckets["unanswerable"][:10], f, indent=2, ensure_ascii=False)

    print(
        f"Extracted {len(curated)} answerable drafts "
        f"(easy/medium/hard up to {per_difficulty} each) and "
        f"{min(10, len(buckets['unanswerable']))} unanswerable drafts -> {out_dir}"
    )
    return {"answerable": curated, "unanswerable": buckets["unanswerable"][:10]}


def generate_with_synthesizer(
    data_path: Path = DATA_PATH,
    sample_size: int = 12,
    out_path: Path = Path("goldens/retriever_deepeval_goldens.json"),
    seed: int = 42,
) -> list[dict]:
    """Generate synthetic golden drafts from QASPER chunks via DeepEval Synthesizer."""
    from deepeval.synthesizer import Synthesizer

    chunks = build_chunks(data_path)
    rng = random.Random(seed)
    sample = rng.sample(chunks, min(sample_size, len(chunks)))
    contexts = [[doc.page_content] for doc in sample]

    synthesizer = Synthesizer(model="gpt-4o-mini")
    goldens = synthesizer.generate_goldens_from_contexts(
        contexts=contexts,
        include_expected_output=True,
        max_goldens_per_context=1,
    )

    rows = []
    for i, (g, doc) in enumerate(zip(goldens, sample), start=1):
        rows.append({
            "id": f"syn_{i:03d}",
            "paper_id": doc.metadata["paper_id"],
            "section": doc.metadata["section"],
            "difficulty": "medium",
            "query": g.input,
            "ideal_answer": g.expected_output,
            "source": f"{doc.metadata['paper_id']} | {doc.metadata['section']}",
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print(f"Wrote {len(rows)} DeepEval Synthesizer draft goldens -> {out_path}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build labeled eval sets from QASPER corpus.")
    parser.add_argument("--mode", choices=["qasper", "synthesizer"], default="qasper")
    parser.add_argument("--per-difficulty", type=int, default=5)
    parser.add_argument("--sample-size", type=int, default=12)
    args = parser.parse_args()

    if args.mode == "qasper":
        generate_from_qasper_annotations(per_difficulty=args.per_difficulty)
    else:
        generate_with_synthesizer(sample_size=args.sample_size)


if __name__ == "__main__":
    main()
