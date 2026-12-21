"""
export_chroma_chunks.py — export all stored chunks from the Chroma store to JSON.

Run from the project root:
    python export_chroma_chunks.py
"""

from collections import Counter
import json

from src.retriever import load_store

store = load_store()
data = store._collection.get(include=["documents", "metadatas"])

dump = [
    {"id": i, "text": d, "meta": m}
    for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])
]
dump.sort(key=lambda c: (str(c["meta"].get("paper_id", "")), c["id"]))

with open("chunks_dump.json", "w", encoding="utf-8") as f:
    json.dump(dump, f, indent=2, ensure_ascii=False)

print(f"Dumped {len(dump)} chunks to chunks_dump.json")

counts = Counter(str(c["meta"].get("paper_id", "?")) for c in dump)
for paper_id in sorted(counts):
    print(f"  paper {paper_id}: {counts[paper_id]} chunks")
