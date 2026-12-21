"""
scripts/prepare_qasper_data.py — Download and curate allenai/qasper into data/.

By default, saves:
  1. data/qasper_validation.parquet   (full 281-paper validation split from HF parquet)
  2. data/qasper_papers.json          (curated 30-paper NLP corpus subset for fast, low-cost RAG & evals)

Run from the project root:
    python scripts/prepare_qasper_data.py
    python scripts/prepare_qasper_data.py --num-papers 50
"""

import argparse
import json
import os
from pathlib import Path

import pyarrow.parquet as pq

DATA_DIR = Path("data")
PARQUET_PATH = DATA_DIR / "qasper_validation.parquet"
CORPUS_PATH = DATA_DIR / "qasper_papers.json"

# 20 rich primary papers (spanning NLP, NER, MT, Summarization, Embeddings, Safety, Bias, Chatbots)
PRIMARY_PAPER_IDS = [
    "1908.10084",  # Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks
    "1909.00512",  # How Contextual are Contextualized Word Representations?
    "1902.09666",  # Predicting the Type and Target of Offensive Posts in Social Media (OLID)
    "1910.06592",  # FacTweet: Profiling Fake News Twitter Accounts
    "1904.09535",  # NeuronBlocks: Building Your NLP DNN Models Like Playing Lego
    "1912.01214",  # Cross-lingual Pre-training Based Transfer for Zero-shot NMT
    "2003.03106",  # Sensitive Data Detection and Classification in Spanish Clinical Text
    "2002.03407",  # Abstractive Summarization for Low Resource Data
    "1810.08699",  # pioNER: Datasets and Baselines for Armenian NER
    "1706.01678",  # Text Summarization using Abstract Meaning Representation
    "1609.00425",  # Identifying Dogmatism in Social Media: Signals and Models
    "1701.08229",  # Feature Studies to Inform Classification of Depressive Symptoms
    "1802.06024",  # Towards a Continuous Knowledge Learning Engine for Chatbots (LiLi)
    "1703.10344",  # Automated News Suggestions for Populating Wikipedia Entity Pages
    "1912.13337",  # What Does My QA Model Know? Devising Controlled Probes
    "1906.01081",  # Handling Divergent Reference Texts when Evaluating Table-to-Text Generation
    "2001.02284",  # Multipurpose Intelligent Process Automation via Conversational Assistant
    "1811.00383",  # Addressing word-order Divergence in Multilingual NMT
    "1901.05287",  # Assessing BERT's Syntactic Abilities
    "1905.12801",  # Reducing Gender Bias in Word-Level Language Models
]


def download_parquet_if_needed(parquet_path: Path) -> None:
    if parquet_path.exists():
        return
    from huggingface_hub import hf_hub_download
    import shutil

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cached = hf_hub_download(
        "allenai/qasper",
        "qasper/validation/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
    )
    shutil.copy2(cached, parquet_path)
    print(f"Downloaded {parquet_path} ({parquet_path.stat().st_size:,} bytes)")


def _to_list(val):
    if val is None:
        return []
    return list(val)


def export_papers(parquet_path: Path, out_path: Path, num_papers: int = 30) -> list[dict]:
    df = pq.read_table(parquet_path).to_pandas()

    by_id = {row["id"]: row for _, row in df.iterrows()}
    selected_rows = []
    seen = set()

    # Include curated primary papers first
    for pid in PRIMARY_PAPER_IDS:
        if pid in by_id and pid not in seen:
            selected_rows.append(by_id[pid])
            seen.add(pid)

    # Fill remaining slots up to num_papers with clean distractor papers
    for _, row in df.iterrows():
        if len(selected_rows) >= num_papers:
            break
        pid = row["id"]
        if pid in seen:
            continue
        sections = _to_list(row["full_text"]["section_name"])
        if len(sections) >= 4:
            selected_rows.append(row)
            seen.add(pid)

    papers = []
    for row in selected_rows:
        ft = row["full_text"]
        sections = []
        for sname, paras in zip(_to_list(ft["section_name"]), _to_list(ft["paragraphs"])):
            clean_paras = [p.strip() for p in _to_list(paras) if p and p.strip()]
            if clean_paras:
                sections.append({
                    "section_name": (sname or "Body").strip(),
                    "paragraphs": clean_paras,
                })

        qas_raw = row["qas"]
        qas = []
        for qi, q_text in enumerate(_to_list(qas_raw["question"])):
            answers = []
            for a in _to_list(qas_raw["answers"][qi]["answer"]):
                answers.append({
                    "unanswerable": bool(a["unanswerable"]),
                    "yes_no": None if a["yes_no"] is None else bool(a["yes_no"]),
                    "extractive_spans": [s for s in _to_list(a["extractive_spans"]) if s],
                    "free_form_answer": (a["free_form_answer"] or "").strip(),
                    "evidence": [
                        e.strip() for e in _to_list(a["evidence"])
                        if e and "FLOAT SELECTED" not in e
                    ],
                })
            qas.append({
                "question_id": qas_raw["question_id"][qi],
                "question": q_text.strip(),
                "answers": answers,
            })

        papers.append({
            "paper_id": row["id"],
            "title": (row["title"] or "").strip(),
            "abstract": (row["abstract"] or "").strip(),
            "sections": sections,
            "qas": qas,
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(papers, f, indent=2, ensure_ascii=False)
    print(f"Exported {len(papers)} QASPER papers -> {out_path}")
    return papers


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare QASPER corpus JSON in data/.")
    parser.add_argument("--num-papers", type=int, default=30, help="Number of papers to include")
    args = parser.parse_args()

    download_parquet_if_needed(PARQUET_PATH)
    export_papers(PARQUET_PATH, CORPUS_PATH, num_papers=args.num_papers)


if __name__ == "__main__":
    main()
