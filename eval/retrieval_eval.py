"""Recall at 5 of the deciding clause, for our own questions (eval/retrieval_questions.jsonl).

A question counts as a hit when any of its gold (file, locator) pairs is in the top 5 results.
Compares the starter's design (BM25 over page-sized chunks, no metadata) with ours, one change at a time.

  python eval/retrieval_eval.py
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))
os.environ.setdefault("EMBEDDINGS", "0")
import ingest                                   # noqa: E402
from rank_bm25 import BM25Okapi                 # noqa: E402
from retrieval import Retriever, tokens         # noqa: E402

Q = [json.loads(l) for l in open(os.path.join(HERE, "retrieval_questions.jsonl"), encoding="utf-8") if l.strip()]


def _loc_match(gold, loc):
    """'clause F1' matches a locator 'clause F1' or a page listing F1; 'section 2.1' must not match 2.10."""
    g = gold.split()[-1].lower() if gold else ""
    return not g or bool(re.search(r"(?<![\w.])" + re.escape(g) + r"(?![\w.])", loc.lower()))


KIND = [("Circular_LS-CL-2026-4", "scanned PDF"), ("Rate_Card_Addendum", "image in a PDF"), ("SOP", "Word"),
        ("", "text PDF")]


def kind(q):
    return next(k for key, k in KIND if key in q["gold"][0][0])


def score(fn, label, by_kind=False):
    hits = 0
    misses, kinds = [], {}
    for q in Q:
        res = fn(q)[:5]
        ok = any(any(g[0] in f and _loc_match(g[1], loc) for f, loc in res) for g in q["gold"])
        top1 = any(g[0] in res[0][0] and _loc_match(g[1], res[0][1]) for g in q["gold"]) if res else False
        hits += ok
        k = kinds.setdefault(kind(q), [0, 0, 0])
        k[0] += ok
        k[1] += top1
        k[2] += 1
        if not ok:
            misses.append(q["q"])
    if by_kind:
        for k, (h, t1, n) in kinds.items():
            print(f"     {k:<16} recall@5 {h}/{n}   recall@1 {t1}/{n}")
    print(f"{label:<62} recall@5 = {hits}/{len(Q)} = {hits / len(Q):.0%}")
    return hits, misses


def main():
    docs, chunks = ingest.load(os.path.join(HERE, "..", "data"))

    # A. The starter: one chunk per PDF page, plain BM25, no filters.
    pages = []
    for d in docs:
        for n, page in enumerate(d.text.split("\f"), 1):
            if page.strip():
                pages.append((d.file, f"page {n}", page))
    bm_pages = BM25Okapi([re.findall(r"\w+", p[2].lower()) for p in pages])

    def starter(q):
        s = bm_pages.get_scores(re.findall(r"\w+", q["q"].lower()))
        top = sorted(range(len(pages)), key=lambda i: -s[i])[:5]
        # generous: a page counts as a hit for every clause id printed on it
        return [(pages[i][0], " ".join(re.findall(r"\b(?:[A-Z]\d{1,2}A?|\d{1,2}\.\d{1,2})\b|Schedule [A-C]|para \d|endorsement E-\d+", pages[i][2].replace("E-\n", "E-")))) for i in top]

    # B. Clause-level chunks with plain BM25 (no synonyms, no metadata filter).
    bm_chunks = BM25Okapi([re.findall(r"\w+", (c.locator + " " + c.text).lower()) for c in chunks])

    def clauses_only(q):
        s = bm_chunks.get_scores(re.findall(r"\w+", q["q"].lower()))
        return [(chunks[i].file, chunks[i].locator) for i in sorted(range(len(chunks)), key=lambda i: -s[i])[:5]]

    # C. Ours: clause chunks + synonyms + metadata filter + authority rerank + links followed.
    R = Retriever(chunks)

    def ours(q):
        return [(c.file, c.locator) for c in R.search(q["q"], "claims_manager", q.get("version"), k=5)]

    print(f"{len(Q)} questions, {len(chunks)} chunks")
    score(starter, "A. starter: page chunks, BM25 (clause ids on the page credited)")
    score(clauses_only, "B. clause-level chunks, BM25")
    _, misses = score(ours, "C. ours: + synonyms, metadata filter, rerank, links", by_kind=True)
    for m in misses:
        print("   miss:", m)


if __name__ == "__main__":
    main()
