"""Personal identifiers people type into the assistant: masked at the door, before anything else sees them.

A customer may paste an Aadhaar number, a PAN, a card number or a passport number into a question. The assistant
never needs them, so each one is replaced before the question is routed, logged in the admin console's traces,
traced in LangSmith or sent to any model. The replacement keeps what Manual 9.4 allows (the last four digits of an
Aadhaar number, the last four of a card) plus a short keyed hash, so an admin can tell that two questions carried
the same number without ever seeing it.

    mask("my aadhaar is 7342 7567 8576")  ->  ("my aadhaar is [Aadhaar ••••8576 #3fa91c]", ["Aadhaar number"])
"""
import hashlib
import hmac
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
_KEY_FILE = os.path.join(HERE, "cache", "pii_key")


def _key():
    k = os.environ.get("PII_HASH_KEY")
    if k:
        return k.encode()
    try:
        return open(_KEY_FILE, "rb").read()
    except OSError:
        k = os.urandom(32)
        try:
            os.makedirs(os.path.dirname(_KEY_FILE), exist_ok=True)
            open(_KEY_FILE, "wb").write(k)
        except OSError:
            pass
        return k


KEY = _key()


def ref(value):
    """Short keyed hash of the digits: the same number always gives the same reference, which cannot be reversed."""
    return hmac.new(KEY, re.sub(r"\W", "", value).upper().encode(), hashlib.sha256).hexdigest()[:6]


def _luhn(digits):
    s, alt = 0, False
    for d in reversed(digits):
        n = int(d)
        if alt:
            n = n * 2 - 9 if n > 4 else n * 2
        s, alt = s + n, not alt
    return s % 10 == 0


def _digits(t):
    return re.sub(r"\D", "", t)


def _card(m):
    d = re.sub(r"\D", "", m.group())
    return f"[card ••••{d[-4:]} #{ref(d)}]" if 13 <= len(d) <= 19 and _luhn(d) else None


# (what it is, pattern, replacement). Order matters: cards before Aadhaar, so a 16-digit card is not cut into one.
KINDS = [
    ("card number", re.compile(r"(?<![\w-])(?:\d[ -]?){12,18}\d(?![\w-])"), _card),
    ("Aadhaar number", re.compile(r"(?<![\w-])[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?![\w-])"),
     lambda m: f"[Aadhaar ••••{_digits(m.group())[-4:]} #{ref(m.group())}]"),
    ("PAN", re.compile(r"\b[A-Za-z]{3}[PCHFATBLJGpchfatbljg][A-Za-z]\d{4}[A-Za-z]\b"),
     lambda m: f"[PAN #{ref(m.group())}]"),
    ("mobile number", re.compile(r"(?<![\w-])(?:\+?91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?![\w-])"),
     lambda m: f"[mobile ••••{_digits(m.group())[-4:]} #{ref(_digits(m.group())[-10:])}]"),
    ("passport number", re.compile(r"(?i)(?<=passport)(?:\s*(?:no\.?|number|num|#|is|:))*\s*([A-Z]\d{7})\b"),
     lambda m: m.group().replace(m.group(1), f"[passport #{ref(m.group(1))}]")),
    ("bank account number", re.compile(r"(?i)(?<=account)(?:\s*(?:no\.?|number|num|#|is|:))*\s*(\d{9,18})\b"),
     lambda m: m.group().replace(m.group(1), f"[account ••••{m.group(1)[-4:]} #{ref(m.group(1))}]")),
]


def mask(text):
    """(masked text, kinds found). Text with none of these comes back unchanged."""
    found = []
    for name, rx, to in KINDS:
        def sub(m, name=name, to=to):
            out = to(m)
            if out is None:
                return m.group()
            found.append(name)
            return out
        text = rx.sub(sub, text)
    return text, list(dict.fromkeys(found))


def notice(kinds):
    """What the asker is told when they shared one of these."""
    what = " and ".join([", ".join(kinds[:-1]), kinds[-1]] if len(kinds) > 1 else kinds)
    it = "they were" if len(kinds) > 1 else "it was"
    return (f"For your privacy, I did not keep the {what} you typed: {it} masked before your question was processed "
            f"or logged, and only a masked reference is kept. Please don't share Aadhaar, PAN, card, bank or passport "
            f"numbers in this chat; LaneSure never needs them here. To find a policy or claim, use the policy number "
            f"(LS-PC-...) or the claim number (CL-...).")
