"""The claims database (read-only) and the arithmetic of a claim, done in code.

The database is opened with mode=ro, so nothing here can change it (rule 4). Every function
returns the figures it used and the citations that decide them, so the answer can name its clauses.
"""
import datetime as dt
import os
import re
import sqlite3

from dates import parse_date, months_between, TODAY, fmt
from kb import metal_rate

_DB = None


def db(data_dir):
    global _DB
    if _DB is None:
        path = os.path.join(data_dir, "database", "lanesure_claims.db")
        _DB = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
        _DB.row_factory = sqlite3.Row
    return _DB


def one(con, q, *a):
    r = con.execute(q, a).fetchone()
    return dict(r) if r else None


def rows(con, q, *a):
    return [dict(r) for r in con.execute(q, a).fetchall()]


def claim_bundle(con, claim_no):
    c = one(con, "select * from claims where claim_no=?", claim_no)
    if not c:
        return None
    p = one(con, "select * from policies where policy_no=?", c["policy_no"])
    return {"claim": c, "policy": p,
            "customer": one(con, "select * from customers where customer_id=?", p["customer_id"]) if p else None,
            "items": rows(con, "select * from claim_items where claim_no=? order by item_id", claim_no),
            "surveys": rows(con, "select * from surveys where claim_no=?", claim_no),
            "payments": rows(con, "select * from payments where claim_no=?", claim_no),
            "garage": one(con, "select * from garages where garage_id=?", c["garage_id"]) if c.get("garage_id") else None}


# ---------------------------------------------------------------- masking (Manual 9.2-9.4)
def mask(value, keep=4):
    s = str(value or "")
    digits = re.sub(r"\D", "", s)
    if "@" in s:
        return "•" * max(0, len(s) - keep) + s[-keep:]
    return "•" * max(0, len(digits) - keep) + digits[-keep:] if digits else s


PHONE = re.compile(r"(?:\+91[\s-]?)?\b0?\d{4,5}[\s-]?\d{5,6}\b")
AADHAAR = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def scrub(text, role):
    """Mask Aadhaar for everyone; phones and emails for anyone but a Claims Manager."""
    text = AADHAAR.sub(lambda m: "XXXX XXXX " + re.sub(r"\D", "", m.group())[-4:], text)
    if role != "claims_manager":
        text = EMAIL.sub(lambda m: mask(m.group()), text)
        text = PHONE.sub(lambda m: "•••••" + re.sub(r"\D", "", m.group())[-4:], text)
    return text


# ---------------------------------------------------------------- payable amount (Wording C3-C8, add-ons)
def payable(kb, con, bundle):
    c, p, items = bundle["claim"], bundle["policy"], bundle["items"]
    w = kb.governing(p["start_date"])
    flat, metal, sched_cite = kb.schedule_a(p["start_date"])
    v = w["version"]
    addons = {a.strip() for a in (p["addons"] or "").split(",") if a.strip()}
    age = months_between(p["registration_date"], c["loss_date"])
    notes, cites = [], [f"{w['file']}, clause C8", f"{sched_cite[0]}, {sched_cite[1]}", f"{w['file']}, Schedule B",
                       "database: claims, claim_items, policies"]
    if p.get("wording_version") and p["wording_version"] != v:
        notes.append(f"the policy record says {p['wording_version']}, but its start date {p['start_date']} makes "
                     f"{v} the governing wording under clause A2; {v} is used")
    # Nil Depreciation: first two non-rejected claims in the policy year, by intimation (N3)
    zd = "ZD" in addons
    addon_file = next((d.file for d in kb.docs if d.doc_type == "addon_wording"), "03_Addon_Covers_Wording.pdf")
    if zd:
        cites.append(f"{addon_file}, clause N1")
        earlier = rows(con, "select claim_no, intimation_date, status from claims where policy_no=? and claim_no<>? "
                            "and status<>'rejected' and (intimation_date<? or (intimation_date=? and claim_no<?))",
                       p["policy_no"], c["claim_no"], c["intimation_date"], c["intimation_date"], c["claim_no"])
        if len(earlier) >= 2:
            zd = False
            notes.append(f"Nil Depreciation already used on {len(earlier)} earlier claims this policy year "
                         f"({', '.join(e['claim_no'] for e in earlier)}), so Schedule A applies in full (clause N3)")
            cites.append(f"{addon_file}, clause N3")
        car_age_at_start = months_between(p["registration_date"], p["start_date"])
        if car_age_at_start > 60:
            notes.append(f"note: the car was {car_age_at_start} months old at policy start, older than clause N4 allows "
                         "for Nil Depreciation; the add-on is on the policy record, so it is applied, but this should be checked")
    gross, parts, labour, cons, lines = 0, 0, 0, 0, []
    for it in items:
        m = (it["material"] or "").lower()
        gross += (it["part_cost"] or 0) + (it["labour_cost"] or 0)
        if m == "consumable":
            cons += it["part_cost"] or 0
            labour += it["labour_cost"] or 0
            continue
        if c["cause"] == "flood_engine" and it["category"] == "engine" and "EP" not in addons:
            lines.append(f"{it['part_name']}: not payable, water damage to the engine without Engine Protect (exception E4)")
            cites.append(f"{w['file']}, clause E4")
            labour += 0
            continue
        rate = metal_rate(metal, age) if m == "metal" else flat.get(m, flat.get("plastic"))
        if zd and m not in ("tyre", "battery"):
            rate = 0
        after = round(it["part_cost"] * (100 - rate) / 100)
        parts += after
        labour += it["labour_cost"] or 0
        lines.append(f"{it['part_name']} ({m}): ₹{it['part_cost']:,} less {rate}% = ₹{after:,}; labour ₹{it['labour_cost']:,}")
    cons_paid = 0
    if "CON" in addons:
        cap = w["c4a_cap"]
        cons_paid = min(cons, cap) if cap else cons
        cites.append(f"{w['file']}, clause C4A")
    elif cons:
        notes.append(f"consumables of ₹{cons:,} are not paid without the Consumables add-on (clause C4)")
        cites.append(f"{w['file']}, clause C4")
    cd = w["cd"]["low"] if (p["engine_cc"] or 0) <= w["cd"]["limit_cc"] else w["cd"]["high"]
    vd = p["voluntary_deductible"] or 0
    ctl = gross > 0.75 * p["idv"]
    if ctl:
        amount = max(0, p["idv"] - cd - vd)
        cites.insert(0, f"{w['file']}, clause C7")
        basis = (f"repairs of ₹{gross:,} exceed 75% of the IDV (₹{p['idv']:,}), so it is a constructive total loss "
                 f"under clause C7: IDV ₹{p['idv']:,} less compulsory deductible ₹{cd:,} less voluntary deductible ₹{vd:,}")
    else:
        amount = max(0, round(parts + labour + cons_paid - cd - vd))
        basis = (f"parts after depreciation ₹{parts:,} + labour ₹{labour:,} + consumables ₹{cons_paid:,} "
                 f"− compulsory deductible ₹{cd:,} − voluntary deductible ₹{vd:,}")
    return {"amount": amount, "version": v, "wording": w, "ctl": ctl, "basis": basis, "lines": lines, "notes": notes,
            "cites": _uniq(cites), "age_months": age, "addons": sorted(addons), "gross": gross}


def _uniq(xs):
    out = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out
