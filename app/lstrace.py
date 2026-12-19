"""LangSmith tracing, optional. Every /ask becomes one trace in LangSmith: the safety check, the route the
question took, the rules-engine handler, the hybrid search with the passages it returned, and each model call in
the pipeline (provider, model, prompt, reply, time). The admin console's own Traces page keeps working either way.

On only when LANGSMITH_API_KEY is set (app/.env locally, Parameter Store /lanesure/LANGSMITH_API_KEY on the
server); LANGSMITH_TRACING=false turns it off again. LANGSMITH_PROJECT names the project (default "lanesure").

Personal data is masked before anything leaves the server: phone numbers, Aadhaar-style 12-digit numbers, e-mail
addresses and anything shaped like an API key. If the langsmith package is missing, every hook here is a no-op.
"""
import functools
import os
import re

try:
    from langsmith import Client, traceable as _ls_traceable
    from langsmith.anonymizer import create_anonymizer
except ImportError:      # tracing is optional; the app runs the same without the package
    Client = None

PROJECT = os.environ.get("LANGSMITH_PROJECT", "lanesure")
MASKS = [
    {"pattern": r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b", "replace": "[aadhaar]"},
    {"pattern": r"(?<![\d-])(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)", "replace": "[phone]"},
    {"pattern": r"[\w.+-]+@[\w-]+\.[\w.-]+", "replace": "[email]"},
    {"pattern": r"\b(?:sk|gsk|lsv2|AIza|xai)[-_A-Za-z0-9]{16,}", "replace": "[key]"},
]

ON = bool(Client and os.environ.get("LANGSMITH_API_KEY")
          and os.environ.get("LANGSMITH_TRACING", "true").lower() not in ("0", "false", "off", "no"))
CLIENT = None
if ON:
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    CLIENT = Client(anonymizer=create_anonymizer(MASKS))


def mask(text):
    """The same masking, for text this app logs or shows itself."""
    for m in MASKS:
        text = re.sub(m["pattern"], m["replace"], text)
    return text


def status():
    return {"on": ON, "project": PROJECT if ON else None,
            "why_not": None if ON else ("langsmith package not installed" if Client is None else "LANGSMITH_API_KEY not set")}


def traceable(name, run_type="chain", **kw):
    """langsmith.traceable when tracing is on; the function itself, untouched, when it is off."""
    def deco(fn):
        if not ON:
            return fn
        return _ls_traceable(name=name, run_type=run_type, client=CLIENT, project_name=PROJECT, **kw)(fn)
    return deco


def _plain(v):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if hasattr(v, "role") and hasattr(v, "id"):          # the asking user: id and role only
        return {"id": v.id, "role": v.role}
    return f"<{type(v).__name__}>"


def handler_inputs(inputs):
    """A rules-engine handler's arguments without the claim bundle and other large objects."""
    return {k: _plain(v) for k, v in inputs.items()}


def search_outputs(out):
    """Retrieved chunks in LangSmith's document format, so the trace shows each passage and where it came from."""
    docs = out if isinstance(out, list) else (out or {}).get("output") or []
    return {"documents": [{"type": "Document", "page_content": getattr(c, "text", str(c))[:1500],
                           "metadata": {"source": getattr(c, "file", ""), "locator": getattr(c, "locator", ""),
                                        "version": getattr(c, "version", ""), "status": getattr(c, "status", "")}}
                          for c in docs]}


def model_call(p, payload, fn):
    """One provider call in the pipeline, traced as an LLM run (provider, model, messages, reply, tokens)."""
    if not ON:
        return fn(p, payload)
    is_chat = "system" in payload or "user" in payload
    meta = {"ls_provider": p.get("integration") or p.get("id"), "ls_model_name": p.get("model") or p.get("kind"),
            "stage": p.get("slot") or p.get("id")}

    def inputs(_):
        if is_chat:
            return {"messages": [{"role": "system", "content": payload.get("system", "")},
                                 {"role": "user", "content": payload.get("user", "")}]}
        return {k: (f"<{len(v)} bytes>" if isinstance(v, (bytes, bytearray)) else _plain(v)) for k, v in payload.items()}

    def outputs(out):
        out = out.get("output") if isinstance(out, dict) and set(out) == {"output"} else out
        if is_chat and isinstance(out, str):
            return {"choices": [{"message": {"role": "assistant", "content": out}}]}
        return {"output": out if isinstance(out, str) else f"<{type(out).__name__}>"}

    run = _ls_traceable(name=f"{p.get('label') or p.get('id')}", run_type="llm" if is_chat else "tool",
                        client=CLIENT, project_name=PROJECT, metadata=meta,
                        process_inputs=inputs, process_outputs=outputs)(functools.partial(fn, p))
    return run(payload)


def note(**meta):
    """Adds metadata (for example cache="hit") to the span that is running now."""
    if not ON:
        return
    from langsmith.run_helpers import get_current_run_tree
    rt = get_current_run_tree()
    if rt is not None:
        rt.metadata.update(meta)


def chat_inputs(d):
    return {"messages": [{"role": "system", "content": d.get("system", "")}, {"role": "user", "content": d.get("user", "")}]}


def chat_outputs(out):
    out = out.get("output") if isinstance(out, dict) and set(out) == {"output"} else out
    return {"choices": [{"message": {"role": "assistant", "content": out or ""}}]}


def flush():
    if CLIENT:
        CLIENT.flush()
