"""Hybrid retrieval over the chunks, filtered by metadata before ranking.

1. Filter: never rank archived, draft, other insurers', restricted (unless the role may see it) or
   unreadable chunks. When the governing wording version is known, drop the other versions.
2. Rank: BM25 on words (with a small domain synonym list for Hinglish and plain-English
   paraphrases), fused by reciprocal rank with embeddings when sentence-transformers is installed.
3. Rerank: authority of the document type, in-force status and an exact match on a clause id.
4. Expand: follow links to the rule in force. A section with a footnote or an endorsement pulls the
   Annexure C rows that amend it; a clause that cites another clause pulls that clause.
"""
import math
import os
import re

from rank_bm25 import BM25Okapi

EXCLUDE = {"archived", "draft", "not_lanesure", "unreadable"}
STOP = set("a an the of to in on for is are was be by at it its this that what which how much many does do can i my me "
           "we our you your with and or if as from under per there their should would will must".split())
SYNONYMS = {  # plain words and Hinglish mapped to the words the documents use
    "report": ["intimate", "intimation"], "reported": ["intimated"], "inform": ["intimate"], "tell": ["intimate"],
    "katega": ["depreciation", "deduct"], "kitna": ["rate"], "nil": ["nil", "depreciation"], "dep": ["depreciation"],
    "zero": ["nil", "depreciation"], "tyre": ["tyres", "tubes"], "tyres": ["tyre", "tubes"],
    "rc": ["registration", "certificate"], "lost": ["lost", "cannot", "produced"], "book": ["certificate"],
    "towing": ["towing", "tow"], "flatbed": ["towing", "flatbed"], "hauled": ["towing"], "tow": ["towing"],
    "spoiler": ["fibreglass", "spoiler"], "bumper": ["plastic", "bumper"], "plastic": ["plastic", "rubber", "nylon"],
    "ncb": ["bonus", "ncb"], "bonus": ["ncb"], "slab": ["slab", "reduced"], "photos": ["photographs", "photo"],
    "photographs": ["photo", "assessed"], "update": ["update", "interval"], "often": ["every", "interval"],
    "cap": ["limit", "up", "per", "maximum"], "capped": ["limit", "maximum"], "maximum": ["limit", "up"], "accident": ["loss", "collision"], "days": ["days", "within"], "newest": ["version", "latest"], "electric": ["electric", "ev", "battery"], "deductible": ["deductible", "compulsory"],
    "consumables": ["consumables", "c4a"],
    "engine": ["engine"], "water": ["water", "flood"], "garage": ["garage", "network"],
}


# words that appear in almost any question to a claims desk and say nothing about which rule is wanted
GENERIC = set("lanesure policy policies claim claims customer customers insurer insurance company please tell about "
              "regarding wording version current currently today after before within while where whom whose between".split())
DOC_OF = {"sop": "sop", "manual": "manual", "circular": "circular"}


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9₹]+(?:\.[0-9]+)?", text.lower()) if t not in STOP]


def expand(q):
    out = []
    for t in tokens(q):
        out.append(t)
        out += SYNONYMS.get(t, [])
    return out


class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.docs_tokens = [tokens(f"{c.title} {c.locator} {c.text}") for c in chunks]
        self.bm25 = BM25Okapi(self.docs_tokens)
        self.emb = self.embedder = self.reranker = None
        self.dense_weight = float(os.environ.get("DENSE_WEIGHT", "0.5"))   # weight of the embedding list in rank fusion
        self.ce_pool = int(os.environ.get("RERANK_POOL", "12"))   # candidates the cross-encoder reads (CPU time grows with it)
        self.ce_weight = float(os.environ.get("RERANK_WEIGHT", "0.15"))   # share of the cross-encoder in the final order
        if os.environ.get("EMBEDDINGS", "1") == "1":
            try:   # bge-small through ONNX (fastembed): no torch, runs on Cloud Run's CPU
                import numpy as np
                from fastembed import TextEmbedding
                self.embedder = TextEmbedding(os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
                self.emb = np.array(list(self.embedder.embed([f"{c.locator}. {c.text[:900]}" for c in chunks])))
            except Exception as e:
                print("embeddings off:", type(e).__name__, str(e)[:80])
        if os.environ.get("RERANKER", "1") == "1":
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
                self.reranker = TextCrossEncoder(os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-base"))
            except Exception as e:
                print("reranker off:", type(e).__name__, str(e)[:80])
        self.by_loc = {(c.file, c.locator.lower()): c for c in chunks}
        # words LaneSure's own documents use (other insurers', drafts and archives do not count)
        self.vocab = {t for c, toks in zip(chunks, self.docs_tokens) if c.status not in EXCLUDE for t in toks}
        self.other_vocab = {t for c, toks in zip(chunks, self.docs_tokens) if c.status == "not_lanesure" for t in toks}

    def other_insurer_only(self, query):
        """Content words that only another insurer's papers use. A question built on such a word is about a rule
        LaneSure's data does not hold (scenario F4: the one document that has it belongs to someone else)."""
        return [t for t in dict.fromkeys(tokens(query))
                if len(t) >= 5 and t not in GENERIC and t in self.other_vocab and t not in self.vocab
                and not any(x in self.vocab for x in SYNONYMS.get(t, []) if x != t)]

    def absent_terms(self, query):
        """Content words that no document uses at all. A soft hint for the model, not a decision: ordinary verbs land here too."""
        return [t for t in dict.fromkeys(tokens(query))
                if len(t) >= 5 and t not in GENERIC and t not in self.vocab and t not in self.other_vocab]

    def allowed(self, c, role, version=None):
        if c.status in EXCLUDE:
            return False
        if c.status == "restricted" and role != "claims_manager":
            return False
        if version and c.doc_type == "wording" and c.version != version:
            return False
        return True

    def search(self, query, role="claims_executive", version=None, k=8, include_other_insurers=False, mode="full"):
        """mode: full | no_rerank | bm25 (bm25 skips the embeddings too; used by the retrieval eval to compare stages)."""
        q = expand(query)
        scores = self.bm25.get_scores(q)
        idx = [i for i, c in enumerate(self.chunks) if self.allowed(c, role, version)
               or (include_other_insurers and c.status == "not_lanesure")]
        ranked = sorted(idx, key=lambda i: -scores[i])[:60]
        fused = {i: 1 / (60 + r) for r, i in enumerate(ranked)}
        if self.emb is not None and mode != "bm25":
            qv = next(iter(self.embedder.embed([query])))
            sims = self.emb @ qv
            for r, i in enumerate(sorted(idx, key=lambda i: -sims[i])[:60]):
                fused[i] = fused.get(i, 0) + self.dense_weight / (60 + r)
        ids = re.findall(r"\b([A-Z]\d{1,2}A?|\d{1,2}\.\d{1,2})\b", query)

        def rerank(i):
            c = self.chunks[i]
            s = fused[i] * (1 + c.authority / 200)
            if c.status != "in_force":
                s *= 0.85
            if any(c.locator.endswith(" " + x) for x in ids):
                s *= 1.5
            return s
        top = sorted(fused, key=lambda i: -rerank(i))
        if not version:   # no policy in view: one copy of each clause, not the same text from versions 3, 4 and 5
            seen, uniq = set(), []
            for i in top:
                c = self.chunks[i]
                key = (c.doc_type, c.locator) if c.doc_type == "wording" else c.id
                if key not in seen:
                    seen.add(key)
                    uniq.append(i)
            top = uniq
        if self.reranker is not None and len(top) > 1 and mode not in ("no_rerank", "bm25"):
            pool = top[:self.ce_pool]   # cross-encoder reads the question and each candidate together; blended with the metadata score
            ce = list(self.reranker.rerank(query, [f"{self.chunks[i].locator}. {self.chunks[i].text[:900]}" for i in pool]))
            lo, hi = min(ce), max(ce)
            norm = {i: (c - lo) / ((hi - lo) or 1) for i, c in zip(pool, ce)}
            w = self.ce_weight
            top = sorted(pool, key=lambda i: -(w * norm[i] + (1 - w) * rerank(i) / max(rerank(j) for j in pool)))
        top = top[:k]
        return self.follow([self.chunks[i] for i in top], role, version)

    def follow(self, hits, role, version):
        """Keep the ranked hits in their order, then add what they point to: endorsements of a section, clauses
        and sections they cite, references into another document. Linked chunks go after the ranked hits so they
        add context without pushing a ranked hit down."""
        out, seen = [], set()

        def push(c):
            if not c or c.id in seen:
                return
            if self.allowed(c, role, version) or c.status in ("withdrawn", "proposed"):
                seen.add(c.id)
                out.append(c)
        for c in hits:
            push(c)
        for c in hits:
            sec = re.match(r"section (\d+\.\d+)", c.locator)
            if sec or "†" in c.text or "Annexure C" in c.text:
                for e in self.chunks:
                    if e.file == c.file and e.meta.get("amends") and sec and e.meta["amends"] == sec.group(1):
                        push(e)
            for ref in re.findall(r"(?:section|definition) (\d+\.\d+)", c.text):
                push(self.by_loc.get((c.file, f"section {ref}")))
            for doc, ref in re.findall(r"\b(SOP|Manual) section (\d+(?:\.\d+)?)", c.text):   # a reference into another document
                for e in self.chunks:
                    if e.doc_type == DOC_OF[doc.lower()] and e.status == "in_force" and e.locator == f"section {ref}":
                        push(e)
            for ref in re.findall(r"clause ([A-Z]\d{1,2}A?)\b", c.text):
                push(self.by_loc.get((c.file, f"clause {ref.lower()}")) or self.by_loc.get((c.file, f"clause {ref}".lower())))
        return out[:16]
