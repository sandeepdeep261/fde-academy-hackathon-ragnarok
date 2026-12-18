"""Retrieval measured on its own, apart from the final answers.

For each question in eval/retrieval_stages.jsonl, is a deciding chunk (file + clause) in the top 1 / top 5 results?
Runs the same question through each stage so a change can be compared with the one before it:
    bm25        keyword search only, filtered by metadata
    +embeddings BM25 and bge-small, merged by reciprocal rank fusion
    +reranker   the full pipeline: cross-encoder rerank, authority and status weighting, reference following
Usage:  python eval/retrieval_stages.py            (from the repository root; writes eval/retrieval_stages_results.md)
"""
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
os.chdir(os.path.join(ROOT, "app"))
import ingest
from retrieval import Retriever

DOCS, CHUNKS = ingest.load(os.path.join(ROOT, "data"))
R = Retriever(CHUNKS)
items = [json.loads(l) for l in open(os.path.join(ROOT, "eval", "retrieval_stages.jsonl"), encoding="utf-8")]


def hit(c, gold):
    return any(f.lower() in c.file.lower() and loc.lower() in c.locator.lower() for f, loc in gold)


bad = [i["id"] for i in items if not any(hit(c, i["gold"]) for c in CHUNKS)]
if bad:
    sys.exit(f"ground truth matches no chunk (fix eval/retrieval_stages.jsonl): {bad}")

STAGES = [("bm25", "bm25"), ("+embeddings", "no_rerank"), ("+reranker (full)", "full")]
res = {name: {} for name, _ in STAGES}
for name, mode in STAGES:
    for it in items:
        hits = R.search(it["q"], it["role"], it.get("version"), k=5, mode=mode)
        ranks = [n for n, c in enumerate(hits[:5], 1) if hit(c, it["gold"])]
        res[name][it["id"]] = ranks[0] if ranks else None

lines = [f"# Retrieval results ({len(items)} questions)", "", "| Stage | Recall@1 | Recall@5 |", "|---|---|---|"]
for name, _ in STAGES:
    r = res[name]
    at1 = sum(1 for v in r.values() if v == 1) / len(items)
    at5 = sum(1 for v in r.values() if v) / len(items)
    lines.append(f"| {name} | {at1:.0%} | {at5:.0%} |")
lines += ["", "## Recall@5 by kind of source", "", "| Source type | n | " + " | ".join(n for n, _ in STAGES) + " |", "|---|---|" + "---|" * len(STAGES)]
types = defaultdict(list)
for it in items:
    types[it["type"]].append(it["id"])
for t, ids in sorted(types.items()):
    lines.append(f"| {t} | {len(ids)} | " + " | ".join(f"{sum(1 for i in ids if res[n][i]) / len(ids):.0%}" for n, _ in STAGES) + " |")
miss = [(it["id"], it["q"]) for it in items if not res["+reranker (full)"][it["id"]]]
lines += ["", "## Misses with the full pipeline", ""] + [f"- {i}: {q}" for i, q in miss]
out = "\n".join(lines)
open(os.path.join(ROOT, "eval", "retrieval_stages_results.md"), "w", encoding="utf-8").write(out + "\n")
print(out)
