"""Structured rules read out of the documents at start-up, so that amounts and dates are worked
out in code. Nothing here hard-codes a rate: each value is parsed from the document that sets it,
and each carries the citation (file, clause) that decides it.

  wordings        per version: effective dates, Schedule A rates, metal bands, Schedule B deductibles,
                  clause F1 intimation limit, clause C4A consumables cap
  addendum        a rate card that replaces Schedule A for policies from a future date
  approval        SOP section 5 limits, varied by circulars and regional memos (region, cause, dates)
  relief          circulars that relax the intimation limit for places and dates
  photo_limit     the chain of circulars on photo assessment, read with withdrawals
  garages         the 1 November register plus every bulletin event up to a date (with corrections)
  metro, regions  Manual 1.14, 1.23, 1.24
  towing          Manual 7.3 with its endorsements in Annexure C (approved, withdrawn, proposed)
  labour          the labour rate card: base rate times the city-tier multiplier (hidden sheet)
  grievance       days to resolve (R2)
"""
import datetime as dt
import re

from dates import parse_date, TODAY


def money(s):
    s = str(s).replace("Rs", "").replace("₹", "").replace("%", "").replace(",", "").strip()
    try:
        return int(float(s))
    except ValueError:
        return None


def _amount_after(text, pat):
    # OCR often reads ₹ as €, % or a stray letter, so accept any of them before an Indian-format amount
    m = re.search(pat + r"\D{0,40}?(?:₹|€|Rs\.?|%|INR|\b)\s*(\d{1,3}(?:,\d{2})*,\d{3}|\d{4,})", text, re.I)
    return money(m.group(1)) if m else None


class KB:
    def __init__(self, docs, chunks):
        self.docs, self.chunks = docs, chunks
        self.by_file = {d.file: d for d in docs}
        self.wordings = {}
        self.addendum = None
        self.notes = []
        for d in docs:
            if d.doc_type == "wording" and d.status == "in_force":
                self.wordings[d.version] = self._wording(d)
            if d.doc_type == "rate_card" and d.readable and d.status == "in_force":
                self.addendum = self._rate_card(d)
        self.metro, self.regions = self._manual_places()
        self.tiers = self._tiers()
        self.endorsements = [c for c in chunks if c.meta.get("endorsement")]
        self.circulars = sorted([d for d in docs if d.doc_type == "circular" and d.readable], key=lambda d: d.effective_from)
        self.memos = [d for d in docs if d.doc_type == "regional_memo"]
        self.approval = self._approval_base()
        self.garage_events = self._garage_events()
        self.register = self._register()
        self.labour = self._labour()
        self.grievance_days = self._grievance()

    # ------------------------------------------------------------ wordings
    def _wording(self, d):
        t = re.sub(r"[ \t]+", " ", d.text)
        w = {"file": d.file, "version": d.version, "effective_from": d.effective_from, "effective_to": "",
             "flat": {}, "metal": [], "cd": {}, "f1": None, "c4a_cap": None}
        sched = t.split("Schedule A:", 1)[-1].split("Schedule B:", 1)[0]
        for key, pat in [("plastic", r"plastic parts"), ("tyre", r"Tyres, tubes and batteries"),
                         ("fibreglass", r"Fibreglass components"), ("glass", r"glass")]:
            m = re.search(pat + r"\s+(\d+%|Nil)", sched, re.I)
            if m:
                w["flat"][key] = 0 if m.group(1).lower() == "nil" else int(m.group(1).rstrip("%"))
        w["flat"]["rubber"] = w["flat"].get("plastic")
        w["flat"]["battery"] = w["flat"].get("tyre")
        w["metal"] = _metal_bands(sched)
        b = t.split("Schedule B:", 1)[-1].split("Schedule C:", 1)[0]
        lo = re.search(r"Up to and including ([\d,]+) cc\s+₹?([\d,]+)", b)
        hi = re.search(r"Above ([\d,]+) cc\s+₹?([\d,]+)", b)
        if lo and hi:
            w["cd"] = {"limit_cc": money(lo.group(1)), "low": money(lo.group(2)), "high": money(hi.group(2))}
        f1 = re.search(r"F1\s+The insured must intimate[^.]*?within (\d+) (hours|days)", t)
        if f1:
            w["f1"] = (int(f1.group(1)), f1.group(2))
        c4a = re.search(r"C4A\s+(.*?)(?:\n\s*C5|\Z)", t, re.S)
        if c4a:
            w["c4a_cap"] = _amount_after(c4a.group(1), r"up to")
        return w

    def _rate_card(self, d):
        t = re.sub(r"[ \t]+", " ", d.text)
        m = re.search(r"start on or after (\d{1,2} \w+ \d{4})", t)
        flat = {}
        for key, pat in [("plastic", r"plastic parts"), ("tyre", r"Tyres, tubes and batteries"),
                         ("fibreglass", r"Fibreglass components"), ("glass", r"glass")]:
            mm = re.search(pat + r"\s*\|?\s+(\d+ ?%|Nil)", t, re.I)
            if mm:
                flat[key] = 0 if mm.group(1).lower() == "nil" else int(mm.group(1).rstrip("% "))
        flat["rubber"], flat["battery"] = flat.get("plastic"), flat.get("tyre")
        return {"file": d.file, "effective_from": parse_date(m.group(1)).isoformat() if m else "", "flat": flat,
                "metal": _metal_bands(t)}

    def governing(self, start_date):
        """Clause A2: the policy start date picks the wording, whatever the date of loss."""
        s = start_date if isinstance(start_date, dt.date) else parse_date(start_date)
        best = None
        for v, w in sorted(self.wordings.items(), key=lambda kv: kv[1]["effective_from"]):
            if w["effective_from"] and parse_date(w["effective_from"]) <= s:
                best = w
        return best or min(self.wordings.values(), key=lambda w: w["effective_from"])

    def schedule_a(self, start_date):
        """Depreciation table for a policy starting on a date: the addendum if it is in force for it."""
        s = start_date if isinstance(start_date, dt.date) else parse_date(start_date)
        if self.addendum and self.addendum["effective_from"] and s >= parse_date(self.addendum["effective_from"]):
            return self.addendum["flat"], self.addendum["metal"], (self.addendum["file"], "Revised Schedule A")
        w = self.governing(s)
        return w["flat"], w["metal"], (w["file"], "Schedule A")

    # ------------------------------------------------------------ manual: places, tiers, towing
    def _manual_places(self):
        man = next((d for d in self.docs if d.doc_type == "manual"), None)
        metro, regions = set(), {}
        if not man:
            return metro, regions
        t = re.sub(r"\s+", " ", man.text)
        m = re.search(r"Metro City: Each of the following cities[^:]*: ([^.]+)\.", t)
        if m:
            metro = {c.strip().lower() for c in re.split(r",| and ", m.group(1)) if c.strip()}
        for m in re.finditer(r"Region ([A-Z][a-z]+-\d): The claims region made up of ([^.]+)\.", t):
            regions[m.group(1)] = {c.strip().lower() for c in re.split(r",| and ", m.group(2)) if c.strip()}
        return metro, regions

    def region_of(self, city):
        for r, cities in self.regions.items():
            if (city or "").lower() in cities:
                return r
        return ""

    def _tiers(self):
        man = next((d for d in self.docs if d.doc_type == "manual"), None)
        tiers = {}
        if man:
            for m in re.finditer(r"(?m)^\s*([A-Z][a-z]+)\s+([123])\s*$", man.text):
                tiers[m.group(1).lower()] = int(m.group(2))
        return tiers

    def towing(self, city, on_date=None):
        """Manual 7.3 limit for a loss in a city, read with Annexure C endorsements in force on the date."""
        on = on_date or TODAY
        man = next(d for d in self.docs if d.doc_type == "manual")
        base = next(c for c in self.chunks if c.file == man.file and c.locator == "section 7.3")
        metro_lim = _amount_after(base.text, r"up to")
        other_lim = _amount_after(base.text.split("anywhere else")[0].split("and up to", 1)[-1], r"") or \
            _amount_after(base.text, r"and up to")
        is_metro = (city or "").lower() in self.metro
        cites = [f"{man.file}, section 7.3", f"{man.file}, section 1.14"]
        used, ignored = None, []
        for e in sorted(self.endorsements, key=lambda c: c.effective_from or ""):
            if e.meta.get("amends") != "7.3":
                continue
            applies_metro = "within a metro" in e.text.lower()
            if applies_metro != is_metro:
                continue
            eff = parse_date(e.effective_from)
            if e.status == "in_force" and eff and eff <= on:
                amt = _amount_after(e.text, r"(?:limit is|raised to)")
                if amt:
                    used = (amt, e)
            else:
                ignored.append(e)
        limit = metro_lim if is_metro else other_lim
        if used:
            limit = used[0]
            cites.insert(0, f"{man.file}, Annexure C, endorsement {used[1].meta['endorsement']}")
        return {"limit": limit, "metro": is_metro, "endorsement": used[1] if used else None, "ignored": ignored, "cites": cites}

    # ------------------------------------------------------------ approval authority
    def _approval_base(self):
        sop = next((d for d in self.docs if d.doc_type == "sop" and d.status == "in_force"), None)
        t = re.sub(r"\s+", " ", sop.text) if sop else ""
        return {"executive": _amount_after(t, r"Claims Executive approves a payable amount up to"),
                "manager": _amount_after(t, r"Claims Manager approves up to"), "file": sop.file if sop else ""}

    def approver(self, payable, ctl, region, cause, intimation_date, approval_date=None):
        on = approval_date or TODAY
        lim = dict(self.approval)
        cites = [f"{self.approval['file']}, section 5"]
        why = "SOP section 5"
        flood = cause.startswith("flood")
        for d in self.circulars + self.memos:
            t = re.sub(r"\s+", " ", d.text)
            if "approv" not in t.lower() or not re.search(r"Claims Executive approves|Executive may approve", t):
                continue
            if d.region and d.region != region:
                continue
            if re.search(r"flood|rainfall|waterlogging", t, re.I) and not flood:
                continue
            win = re.search(r"intimated on or after (\d{1,2} \w+ \d{4})(?: and before (\d{1,2} \w+ \d{4}))?", t)
            if win:
                a, b = parse_date(win.group(1)), parse_date(win.group(2)) if win.group(2) else None
                idt = parse_date(intimation_date)
                every = re.search(r"applies to every approval made on or after its date", t)
                if not every and (idt < a or (b and idt >= b)):
                    continue
                if every and parse_date(d.effective_from) > on:
                    continue
            ex = _amount_after(t, r"(?:Claims Executive approves a payable amount up to|Executive may approve a payable amount up to)")
            if ex:
                lim["executive"] = ex
                cites.insert(0, f"{d.file}, para 2")
                why = f"{d.title or d.file}"
        if ctl:
            return "Head of Claims", "every constructive total loss goes to the Head of Claims", cites, lim
        if payable <= lim["executive"]:
            return "Claims Executive", why, cites, lim
        if payable <= lim["manager"]:
            return "Claims Manager", why, cites, lim
        return "Head of Claims", why, cites, lim

    # ------------------------------------------------------------ intimation relief
    def intimation_limit(self, policy_start, loss_date, loss_city, cause):
        w = self.governing(policy_start)
        n, unit = w["f1"]
        limit = dt.timedelta(hours=n) if unit == "hours" else dt.timedelta(days=n)
        cite, text = f"{w['file']}, clause F1", f"{n} {unit} under clause F1 of wording {w['version']}"
        ld = parse_date(loss_date)
        for d in self.circulars:
            t = re.sub(r"\s+", " ", d.text)
            m = re.search(r"intimated within (\d+) days of the loss", t)
            per = re.search(r"between (\d{1,2} \w+ \d{4}) and (\d{1,2} \w+ \d{4}) in ([A-Z][^.]+)\.", t)
            if not (m and per):
                continue
            a, b = parse_date(per.group(1)), parse_date(per.group(2))
            cities = {c.strip().lower() for c in re.split(r",| and ", per.group(3))}
            weather = re.search(r"flood|rainfall", t, re.I)
            if a <= ld <= b and (loss_city or "").lower() in cities and (not weather or cause.startswith("flood")):
                limit, cite = dt.timedelta(days=int(m.group(1))), f"{d.file}, para 2"
                text = f"{m.group(1)} days under {d.title} (relief for {per.group(3)}, {per.group(1)} to {per.group(2)})"
        return limit, text, cite, w

    # ------------------------------------------------------------ photo-assessment limit (chain of circulars)
    def photo_limit(self, cause="collision", on=None, region=""):
        on = on or TODAY
        sop = next(d for d in self.docs if d.doc_type == "sop" and d.status == "in_force")
        base = _amount_after(re.sub(r"\s+", " ", sop.text), r"estimate exceeds")
        limit, cite, chain = base, f"{sop.file}, section 4", [f"SOP section 4: ₹{base:,}"]
        withdrawn = {}
        for d in self.circulars:
            t = re.sub(r"\s+", " ", d.text)
            for m in re.finditer(r"LS/CL/(\d{4})/(\d+) on photo assessment is withdrawn with effect from (\d{1,2} \w+ \d{4})", t):
                withdrawn[f"{m.group(1)}-{m.group(2)}"] = parse_date(m.group(3))
        for d in self.circulars:
            t = re.sub(r"\s+", " ", d.text)
            if not re.search(r"assessed on photographs", t, re.I):
                continue
            num = re.search(r"(\d{4})/(\d+)", d.title or "")
            key = f"{num.group(1)}-{num.group(2)}" if num else d.file
            m = re.search(r"(?:With|with) effect from (\d{1,2} \w+ \d{4}).{0,120}?collision claim.{0,60}?up to ₹?\s*([\d,]{5,})", t)
            if not m:
                continue
            eff = parse_date(m.group(1))
            if eff and eff <= on and cause == "collision":
                if key in withdrawn and withdrawn[key] <= on:
                    chain.append(f"{d.title}: withdrawn from {withdrawn[key]}")
                    continue
                limit, cite = money(m.group(2)), f"{d.file}, para 1"
                chain.append(f"{d.title}: ₹{limit:,} from {eff}")
        return limit, cite, chain

    # ------------------------------------------------------------ garages
    def _register(self):
        reg = {}
        d = next((d for d in self.docs if d.doc_type == "garage_register"), None)
        if not d:
            return reg
        for s in d.sheets.values():
            rows = s["rows"]
            hdr_i = next((i for i, r in enumerate(rows) if r and r[0] == "garage_id"), None)
            if hdr_i is None:
                continue
            hdr = rows[hdr_i]
            for r in rows[hdr_i + 1:]:
                if r and r[0]:
                    reg[str(r[0])] = dict(zip(hdr, r))
        m = re.search(r"as_of_(\d{4}-\d{2}-\d{2})", d.file)
        self.register_date, self.register_file = (m.group(1) if m else "2026-11-01"), d.file
        return reg

    def _garage_events(self):
        ev = []
        for d in sorted([d for d in self.docs if d.doc_type == "bulletin"], key=lambda d: d.effective_from):
            for line in d.text.splitlines():
                l = line.strip("-* ").strip()
                g = re.search(r"garage (G-\d+)", l)
                if not g:
                    continue
                if l.lower().startswith("correction"):
                    m = re.search(r"from (\d{1,2} \w+ \d{4}), not (\d{1,2} \w+ \d{4})", l)
                    if m:
                        for e in ev:
                            if e["garage"] == g.group(1) and e["date"] == parse_date(m.group(2)):
                                e["date"], e["corrected_by"] = parse_date(m.group(1)), d.file
                    continue
                m = re.search(r"From (\d{1,2} \w+ \d{4})", l)
                if not m:
                    continue
                low = l.lower()
                state = False if "suspended" in low else True if any(k in low for k in ("back in", "joined", "reinstated", "returned", "added")) else None
                if state is None:
                    continue
                ev.append({"garage": g.group(1), "date": parse_date(m.group(1)), "cashless": state, "file": d.file, "text": l})
        return ev

    def garage_status(self, gid, on=None):
        on = on or TODAY
        reg = self.register.get(gid)
        state = (str(reg.get("cashless", "")).lower() == "yes") if reg else False
        src = [f"{self.register_file}, sheet Network"] if reg else []
        why = f"listed as {'cashless' if state else 'not cashless'} on the register of {self.register_date}" if reg else "not on the register"
        reg_date = parse_date(self.register_date)
        last = None
        for e in sorted(self.garage_events, key=lambda e: e["date"]):
            if e["garage"] != gid or e["date"] > on:
                continue
            if e["date"] < reg_date and reg:   # the register already reflects events before its date
                continue
            last, state = e, e["cashless"]
        # events before the register date matter for questions about earlier dates
        if on < reg_date:
            state, last = (True if reg else False), None
            for e in sorted(self.garage_events, key=lambda e: e["date"]):
                if e["garage"] == gid and e["date"] <= on:
                    state, last = e["cashless"], e
        if last:
            why = last["text"]
            src.insert(0, f"{last['file']}")
        return state, why, src, reg

    # ------------------------------------------------------------ labour rates
    def _labour(self):
        d = next((d for d in self.docs if d.doc_type == "labour_rates"), None)
        if not d:
            return None
        out = {"file": d.file, "rates": {}, "mult": {}}
        for name, s in d.sheets.items():
            if "superseded" in name.lower() or s["state"] == "veryHidden":
                continue
            rows = s["rows"]
            if rows and rows[0] and str(rows[0][0]).lower() == "city tier":
                for r in rows[1:]:
                    if r[0]:
                        out["mult"][int(re.sub(r"\D", "", str(r[0])))] = float(r[1])
                out["mult_sheet"] = name
            elif rows and rows[0] and str(rows[0][0]).lower() == "operation":
                out["sheet"] = name
                for r in rows[1:]:
                    if r[0] and isinstance(r[2], (int, float)):
                        out["rates"][str(r[0]).lower()] = {"unit": r[1], "base": r[2]}
        return out

    def _grievance(self):
        d = next((d for d in self.docs if d.doc_type == "grievance_policy"), None)
        if not d:
            return None
        m = re.search(r"resolves it within (\d+) (days|working days)", d.text)
        return (int(m.group(1)), m.group(2), f"{d.file}, clause R2") if m else None


def _metal_bands(text):
    """(upper bound in months, rate) pairs from a metal-parts table, in order."""
    bands = []
    for m in re.finditer(r"(Not exceeding 6 months|6 months, not exceeding 1 year|Exceeding 6 months, not exceeding 1 year|"
                         r"not exceeding (\d+) years?|Exceeding 10 years|above 10 years|6 months to 1 year|(\d+) to (\d+) years)"
                         r"\s*\|?\s*(\d+)%", text, re.I):
        label, rate = m.group(1).lower(), int(m.group(5))
        if "not exceeding 6 months" in label:
            ub = 6
        elif "1 year" in label and ("6 months" in label):
            ub = 12
        elif m.group(2):
            ub = int(m.group(2)) * 12
        elif m.group(4):
            ub = int(m.group(4)) * 12
        else:
            ub = 10 ** 6
        bands.append((ub, rate))
    seen, out = set(), []
    for b in bands:
        if b[0] not in seen:
            seen.add(b[0])
            out.append(b)
    return sorted(out)


def metal_rate(bands, months):
    for ub, rate in bands:
        if months <= ub:
            return rate
    return bands[-1][1]
