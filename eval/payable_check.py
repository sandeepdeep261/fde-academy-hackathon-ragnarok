"""The payable engine against every payable amount already recorded in the claims database.

The database holds the approved amount for approved and settled claims. Our engine works each one out
again from the documents (wording version by start date, Schedule A and B, add-ons, C7, C8). A match
to the rupee on all of them is the strongest check we have that the rules were read correctly.

  python eval/payable_check.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))
os.environ.setdefault("EMBEDDINGS", "0")
import claims as cl   # noqa: E402
import ingest         # noqa: E402
from kb import KB     # noqa: E402

data = os.path.join(HERE, "..", "data")
docs, chunks = ingest.load(data)
K, con = KB(docs, chunks), cl.db(data)
rows = cl.rows(con, "select claim_no, payable_amount from claims where payable_amount is not null")
bad = []
for r in rows:
    got = cl.payable(K, con, cl.claim_bundle(con, r["claim_no"]))["amount"]
    if abs(got - r["payable_amount"]) > 1:
        bad.append((r["claim_no"], r["payable_amount"], got))
print(f"{len(rows) - len(bad)} of {len(rows)} recorded payable amounts reproduced to the rupee")
for b in bad[:20]:
    print("  differs:", b)
