"""Per-request trace: what the assistant did to answer one question (route, retrieval, providers, timing).

The /ask handler opens a trace; any module records events with event(). The admin console reads the most
recent traces. Traces are held in memory only and carry the question and the answer, already masked for
the asker's role.
"""
import contextvars
import itertools
import time
from collections import deque

_current = contextvars.ContextVar("trace", default=None)
_ids = itertools.count(1)
RECENT = deque(maxlen=200)


def start(question, user):
    t = {"id": next(_ids), "at": time.strftime("%Y-%m-%d %H:%M:%S"), "question": question,
         "user": {"id": user.id, "role": user.role}, "events": [], "_t0": time.time()}
    _current.set(t)
    return t


def event(kind, **data):
    t = _current.get()
    if t is not None:
        t["events"].append({"kind": kind, "ms": int((time.time() - t["_t0"]) * 1000), **data})


def finish(response):
    t = _current.get()
    if t is None:
        return
    t["response"] = response
    t["total_ms"] = int((time.time() - t.pop("_t0")) * 1000)
    RECENT.appendleft(t)
    _current.set(None)


def recent(n=50):
    return list(itertools.islice(RECENT, n))


def by_id(tid):
    return next((t for t in RECENT if t["id"] == tid), None)


def current_id():
    t = _current.get()
    return t["id"] if t else None
