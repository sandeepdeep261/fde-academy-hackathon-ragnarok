"""Dates in the many shapes the data room and the questions use."""
import datetime as dt
import os
import re

MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
TODAY = dt.date.fromisoformat(os.environ.get("SCENARIO_DATE", "2026-12-18"))  # DATA.md: "today" is 18 December 2026


def parse_date(s):
    if not s:
        return None
    s = str(s).strip().lower().replace(",", " ")
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.search(r"(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([a-z]{3,9})\.?\s+(\d{4})", s)
    if m and m.group(2)[:3] in MONTHS:
        return dt.date(int(m.group(3)), MONTHS[m.group(2)[:3]], int(m.group(1)))
    m = re.search(r"([a-z]{3,9})\s+(\d{1,2})(?:st|nd|rd|th)?\s+(\d{4})", s)
    if m and m.group(1)[:3] in MONTHS:
        return dt.date(int(m.group(3)), MONTHS[m.group(1)[:3]], int(m.group(2)))
    m = re.search(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b", s)
    if m:
        y = int(m.group(3))
        return dt.date(y + 2000 if y < 100 else y, int(m.group(2)), int(m.group(1)))
    return None


def fmt(d):
    return f"{d.day} {d.strftime('%B %Y')}"


def months_between(a, b):
    """Completed months from a to b (Wording B5: vehicle age)."""
    a, b = parse_date(a) if isinstance(a, str) else a, parse_date(b) if isinstance(b, str) else b
    m = (b.year - a.year) * 12 + b.month - a.month
    return m - 1 if b.day < a.day else m


def date_in_question(q):
    """A date the question is about: an explicit date, or today."""
    d = parse_date(q)
    if d:
        return d, True
    return TODAY, False
