"""
Retrieval evaluation: does the chunk containing the answer get retrieved?

Indexes sample_docs/ with each chunking setup, asks every question in
questions.json, and checks whether the retrieved chunks contain the expected
fact (whitespace-normalised). Free to run: no LLM calls, only the local
embedding model.

    python eval/run_eval.py

Metrics:
  hit@1, hit@3  share of questions whose fact is in the top 1 / top 3 chunks
  MRR           mean of 1/rank of the first chunk containing the fact
"""
import json
import re
import sys
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.ingestion import chunk_text, extract_text  # noqa: E402

SETUPS = [  # (strategy, chunk_size, overlap)
    ("fixed", 800, 100),
    ("fixed", 400, 50),
    ("paragraph", 800, 0),
    ("paragraph", 400, 0),
]
K = 3


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def evaluate(strategy, size, overlap, docs, questions, client):
    col = client.create_collection(f"eval-{strategy}-{size}", configuration={"hnsw": {"space": "cosine"}})
    n_chunks = 0
    for name, text in docs.items():
        chunks = chunk_text(text, size, overlap, strategy)
        col.add(documents=chunks, ids=[f"{name}-{i}" for i in range(len(chunks))])
        n_chunks += len(chunks)

    ranks = []
    for q in questions:
        got = col.query(query_texts=[q["question"]], n_results=K)["documents"][0]
        fact = norm(q["fact"])
        ranks.append(next((i + 1 for i, c in enumerate(got) if fact in norm(c)), None))

    n = len(questions)
    return {
        "setup": f"{strategy} size={size} overlap={overlap}",
        "chunks": n_chunks,
        "hit@1": sum(r == 1 for r in ranks) / n,
        f"hit@{K}": sum(r is not None for r in ranks) / n,
        "MRR": sum(1 / r for r in ranks if r) / n,
        "misses": [q["question"] for q, r in zip(questions, ranks) if r is None],
    }


def main():
    questions = json.loads((ROOT / "eval" / "questions.json").read_text())
    docs = {p.name: extract_text(str(p)) for p in sorted((ROOT / "sample_docs").glob("*.md"))}
    client = chromadb.EphemeralClient()

    print(f"{len(questions)} questions, {len(docs)} documents\n")
    print(f"{'setup':<32}{'chunks':>7}{'hit@1':>8}{f'hit@{K}':>8}{'MRR':>7}")
    results = [evaluate(*s, docs, questions, client) for s in SETUPS]
    for r in results:
        print(f"{r['setup']:<32}{r['chunks']:>7}{r['hit@1']:>8.0%}{r[f'hit@{K}']:>8.0%}{r['MRR']:>7.2f}")
    for r in results:
        for m in r["misses"]:
            print(f"  missed ({r['setup']}): {m}")


if __name__ == "__main__":
    main()
