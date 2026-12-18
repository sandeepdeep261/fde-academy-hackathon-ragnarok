"""AI registry: integrations (AI services), pipelines (which service and model does each job, in what order) and the
open-source engines that run on our own server as the last fallback of every pipeline.

Capabilities
  llm     chat completion: answers open questions from retrieved clauses
  ocr     text from an image: scans, handwriting, screenshots, table images (at ingestion)
  stt     speech to text: the spoken question, recorded calls
  tts     text to speech: the answer read aloud

Integrations are OpenAI-compatible services (OpenRouter, Groq, OpenAI, Anthropic, DeepSeek, Gemini, Mistral, Together,
xAI, a self-hosted Ollama, or any custom endpoint added in the console). A pipeline has up to three slots (primary,
secondary, tertiary), each an integration plus a model. run() tries the slots in order, then the local open-source
engines (PaddleOCR models, Tesseract, faster-whisper, Kokoro, a Qwen model on our server); for the language model the
final fallback is built in: the rules engine and an extractive answer. A provider that fails 3 times in a row is
skipped for 60 seconds (circuit breaker). Every attempt is recorded on the request's trace (tracing.py).

Config: defaults in config/ai.json (committed). Console edits go to PROVIDERS_STATE (default
app/cache/providers.local.json). Keys are write-only: the console's key store (SECRETS_FILE, owner-only) or the host
environment; the console is told only whether a key is set and where from.
"""
import base64
import contextvars
import copy
import io
import json
import os
import re
import threading
import time
import urllib.request

import tracing as tr

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULTS = os.path.join(HERE, "config", "ai.json")
STATE = os.environ.get("PROVIDERS_STATE", os.path.join(HERE, "cache", "providers.local.json"))
CAPABILITIES = ("llm", "ocr", "stt", "tts")
KIND = {"llm": "openai_chat", "ocr": "openai_vision", "stt": "openai_stt", "tts": "openai_tts"}
SLOTS = ("primary", "secondary", "tertiary")
FAIL_LIMIT, COOLDOWN = 3, 60
SECRETS = os.environ.get("SECRETS_FILE", os.path.join(HERE, "cache", "secrets.local.json"))
NAME_OK = re.compile(r"^[A-Z][A-Z0-9_]{2,63}$")
LOCKED = {"ADMIN_TOKEN"}            # the console's own gate is set on the host, never from the console
EXTRA_SECRETS = {"SIU_PDF_PASSWORD": "Opens the SIU file at ingestion: takes effect at the next restart"}
MODELS_OFF = contextvars.ContextVar("models_off", default=False)   # scorecard "without AI": language models switched off

USAGE = os.path.join(os.path.dirname(STATE), "usage.jsonl")
_lock = threading.Lock()
_usage_tl = threading.local()     # token counts reported by the last model call on this thread
_health = {}   # provider id -> {"calls", "failures", "streak", "last_ms", "last_error", "open_until"}


class NotAvailable(Exception):
    """The provider cannot run here (no key, library not installed); try the next one without counting a failure."""


def _defaults():
    return json.load(open(DEFAULTS, encoding="utf-8"))


def _read_state():
    try:
        return json.load(open(STATE, encoding="utf-8")) if os.path.exists(STATE) else {}
    except Exception as e:
        print(f"providers: ignoring unreadable {STATE}: {e}")
        return {}


def _load():
    d, st = _defaults(), _read_state()
    integ = {i["id"]: {**i, "custom": False} for i in d["integrations"]}
    for c in st.get("custom_integrations", []):
        integ[c["id"]] = {**c, "custom": True}
    for i in integ.values():
        if i.get("base_url_env") and os.environ.get(i["base_url_env"]):
            i["base_url"] = os.environ[i["base_url_env"]]
        i["models"] = st.get("models", {}).get(i["id"], [])
        i["models_at"] = st.get("models_at", {}).get(i["id"])
    pipes = {c: st.get("pipelines", {}).get(c, d["pipelines"].get(c, [])) for c in CAPABILITIES}
    return {"integrations": integ, "pipelines": pipes, "local": d["local"], "disabled": set(st.get("disabled", []))}


def _build():
    """The flat, ordered provider list run() walks: pipeline slots first, then the local open-source engines."""
    out = []
    for cap in CAPABILITIES:
        for n, slot in enumerate(CONFIG["pipelines"][cap][:3]):
            i = CONFIG["integrations"].get(slot.get("integration"))
            if not i or not slot.get("model"):
                continue
            pid = f"{cap}-{SLOTS[n]}"
            p = {"id": pid, "capability": cap, "kind": KIND[cap], "slot": SLOTS[n], "role": SLOTS[n], "order": n + 1,
                 "integration": i["id"], "label": f"{i['name']} · {slot['model']}", "base_url": i["base_url"],
                 "model": slot["model"], "key_env": i.get("key_env", ""), "enabled": pid not in CONFIG["disabled"],
                 "open_source": bool(i.get("self_hosted"))}
            if cap == "tts":
                p["voice"] = slot.get("voice") or "alloy"
            out.append(p)
        for n, l in enumerate([l for l in CONFIG["local"] if l["capability"] == cap]):
            p = {**l, "slot": "open-source fallback", "role": "fallback", "order": 10 + n, "enabled": l["id"] not in CONFIG["disabled"]}
            if l.get("integration"):
                i = CONFIG["integrations"][l["integration"]]
                p.update(base_url=i["base_url"], key_env=i.get("key_env", ""))
            out.append(p)
    return out


CONFIG = _load()
PROVIDERS = _build()


def _save(**changes):
    st = _read_state()
    st.update(changes)
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    tmp = STATE + ".tmp"
    json.dump(st, open(tmp, "w", encoding="utf-8"), indent=1)
    os.replace(tmp, STATE)


def _reload():
    global CONFIG, PROVIDERS
    CONFIG = _load()
    PROVIDERS = _build()


def providers(capability=None):
    ps = [p for p in PROVIDERS if capability in (None, p["capability"])]
    return sorted(ps, key=lambda p: (CAPABILITIES.index(p["capability"]), p.get("order", 99)))


def get(pid):
    return next((p for p in PROVIDERS if p["id"] == pid), None)


# ------------------------------------------------------------------ integrations
def integrations():
    out = []
    for i in CONFIG["integrations"].values():
        env = i.get("key_env", "")
        connected = (not env) or bool(os.environ.get(env))
        used = [f"{SLOTS[n]} {c}" for c in CAPABILITIES for n, s in enumerate(CONFIG["pipelines"][c][:3]) if s.get("integration") == i["id"]]
        used += [f"open-source fallback {l['capability']}" for l in CONFIG["local"] if l.get("integration") == i["id"]]
        out.append({k: v for k, v in i.items() if k != "models"} | {
            "connected": connected, "key_set": bool(env and os.environ.get(env)),
            "key_source": _key_source(env), "models_count": len(i.get("models", [])), "used_in": used})
    return sorted(out, key=lambda x: (not x["used_in"], not x["connected"], x["custom"], x["name"].lower()))


def _key_source(env):
    if not env:
        return "no key needed"
    if env in _read_secrets():
        return "console"
    return "environment" if os.environ.get(env) else None


def add_integration(spec):
    name = str(spec.get("name", "")).strip()
    base = str(spec.get("base_url", "")).strip().rstrip("/")
    key_env = str(spec.get("key_env", "")).strip().upper()
    caps = [c for c in spec.get("capabilities", []) if c in CAPABILITIES] or ["llm"]
    if not name:
        raise ValueError("name is required")
    if not re.match(r"^https?://[^\s/]+", base):
        raise ValueError("base URL must start with http:// or https://")
    if key_env and (not NAME_OK.match(key_env) or key_env in LOCKED):
        raise ValueError("key name must be capitals, digits and _ (for example ACME_API_KEY)")
    with _lock:
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:24] or "custom"
        iid, n = f"custom-{slug}", 2
        while iid in CONFIG["integrations"]:
            iid, n = f"custom-{slug}-{n}", n + 1
        st = _read_state()
        custom = st.get("custom_integrations", []) + [{"id": iid, "name": name, "base_url": base, "key_env": key_env,
                                                         "capabilities": caps, "blurb": "Added in the console.", "suggested": {}}]
        _save(custom_integrations=custom)
        _reload()
    return iid


def remove_integration(iid):
    with _lock:
        i = CONFIG["integrations"].get(iid)
        if not i or not i.get("custom"):
            raise ValueError("only integrations added in the console can be removed")
        st = _read_state()
        pipes = {c: [s for s in CONFIG["pipelines"][c] if s.get("integration") != iid] for c in CAPABILITIES}
        _save(custom_integrations=[c for c in st.get("custom_integrations", []) if c["id"] != iid], pipelines=pipes)
        _reload()


def fetch_models(iid):
    """Asks the service which models it offers (GET {base}/models) and keeps the list for the pipeline editor."""
    i = CONFIG["integrations"].get(iid)
    if not i:
        raise ValueError("no such integration")
    env = i.get("key_env", "")
    key = os.environ.get(env, "") if env else ""
    if env and not key:
        raise ValueError(f"set {env} first")
    headers = {"Accept": "application/json", "User-Agent": "lanesure-console"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if "anthropic.com" in i["base_url"]:
        headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(urllib.request.Request(i["base_url"] + "/models", headers=headers), timeout=20) as r:
            data = json.load(r)
    except Exception as e:
        raise ValueError(f"could not list models: {type(e).__name__}: {str(e)[:120]}")
    rows = data.get("data", data.get("models", [])) if isinstance(data, dict) else data
    meta = {}
    for m in rows:
        if not isinstance(m, dict):
            m = {"id": str(m)}
        mid = re.sub(r"^models/", "", m.get("id") or m.get("name") or "")
        if not mid:
            continue
        pr = m.get("pricing") or {}
        row = {"ctx": m.get("context_length") or m.get("context_window") or m.get("max_context_length"), "name": m.get("name") or mid}
        try:   # OpenRouter publishes prices per token; we keep them per million tokens
            row["in"], row["out"] = round(float(pr["prompt"]) * 1e6, 4), round(float(pr["completion"]) * 1e6, 4)
        except (KeyError, TypeError, ValueError):
            pass
        meta[mid] = row
    ids = sorted(meta)[:3000]
    with _lock:
        st = _read_state()
        _save(models={**st.get("models", {}), iid: ids}, models_at={**st.get("models_at", {}), iid: int(time.time())},
              models_meta={**st.get("models_meta", {}), iid: {k: meta[k] for k in ids}})
        _reload()
    return ids


# ------------------------------------------------------------------ models, prices, usage and cost
def models_table(iid):
    i = CONFIG["integrations"].get(iid)
    if not i:
        raise ValueError("no such integration")
    st = _read_state()
    meta, prices = st.get("models_meta", {}).get(iid, {}), st.get("prices", {}).get(iid, {})
    names = list(dict.fromkeys([m for c in i.get("suggested", {}).values() for m in c] + list(prices) + i.get("models", [])))
    used = {s["model"]: f"{SLOTS[n]} {c}" for c in CAPABILITIES for n, s in enumerate(CONFIG["pipelines"][c][:3]) if s.get("integration") == iid}
    out = []
    for m in names:
        p = price_of(iid, m)
        out.append({"model": m, "ctx": meta.get(m, {}).get("ctx"), "in": p[0], "out": p[1], "price_source": p[2],
                    "free": p[0] == 0 and p[1] == 0 and p[2] != "unknown", "used_in": used.get(m), "fetched": m in meta})
    return out


def price_of(iid, model):
    """(input, output) dollars per million tokens and where the price came from."""
    i = CONFIG["integrations"].get(iid) or {}
    if i.get("self_hosted") or model.endswith(":free"):
        return 0.0, 0.0, "free"
    st = _read_state()
    p = st.get("prices", {}).get(iid, {}).get(model)
    if p:
        return float(p["in"]), float(p["out"]), "set in console"
    m = st.get("models_meta", {}).get(iid, {}).get(model, {})
    if "in" in m:
        return m["in"], m["out"], "from the provider"
    return 0.0, 0.0, "unknown"


def set_price(iid, model, pin, pout):
    if iid not in CONFIG["integrations"] or not model:
        raise ValueError("unknown provider or model")
    with _lock:
        st = _read_state()
        prices = st.get("prices", {})
        prices.setdefault(iid, {})[model] = {"in": max(0.0, float(pin)), "out": max(0.0, float(pout))}
        _save(prices=prices)


_ledger = []


def _load_ledger():
    try:
        with open(USAGE, encoding="utf-8") as f:
            return [json.loads(l) for l in f.readlines()[-5000:] if l.strip()]
    except OSError:
        return []


_ledger = _load_ledger()


def _record(p, ok, ms, error=None):
    tin, tout = getattr(_usage_tl, "tokens", (0, 0))
    _usage_tl.tokens = (0, 0)
    iid = p.get("integration") or ("local" if p.get("slot") == "open-source fallback" else "")
    pin, pout, src = price_of(iid, p.get("model", "")) if iid and iid != "local" else (0.0, 0.0, "free")
    if p.get("slot") == "open-source fallback":
        pin, pout, src = 0.0, 0.0, "free"
    row = {"at": time.time(), "cap": p["capability"], "provider": p["id"], "label": p.get("label"), "integration": iid,
           "model": p.get("model") or p.get("kind"), "slot": p.get("slot"), "ok": ok, "ms": ms, "in": tin, "out": tout,
           "cost": round((tin * pin + tout * pout) / 1e6, 6), "priced": src != "unknown", "error": (error or "")[:160],
           "request": tr.current_id() if hasattr(tr, "current_id") else None}
    with _lock:
        _ledger.append(row)
        del _ledger[:-5000]
        try:
            os.makedirs(os.path.dirname(USAGE), exist_ok=True)
            with open(USAGE, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except OSError:
            pass


def usage(limit=200):
    rows = list(_ledger)
    day = time.strftime("%Y-%m-%d")
    today = [r for r in rows if time.strftime("%Y-%m-%d", time.localtime(r["at"])) == day]
    def agg(rs):
        calls = len(rs)
        return {"calls": calls, "ok": sum(r["ok"] for r in rs), "failed": calls - sum(r["ok"] for r in rs),
                "tokens_in": sum(r["in"] for r in rs), "tokens_out": sum(r["out"] for r in rs),
                "cost": round(sum(r["cost"] for r in rs), 4), "unpriced": sum(1 for r in rs if r["ok"] and not r["priced"]),
                "avg_ms": int(sum(r["ms"] for r in rs) / calls) if calls else None}
    groups = {}
    for r in rows:
        groups.setdefault((r["cap"], r.get("label") or r["provider"]), []).append(r)
    by = sorted([{"cap": c, "label": l, **agg(rs)} for (c, l), rs in groups.items()], key=lambda x: (-x["cost"], -x["calls"]))
    return {"today": agg(today), "all": agg(rows), "by_provider": by, "recent": list(reversed(rows[-limit:]))}


def models_of(iid):
    i = CONFIG["integrations"].get(iid)
    return i.get("models", []) if i else []


# ------------------------------------------------------------------ pipelines
def pipelines():
    out = {}
    for cap in CAPABILITIES:
        ps = providers(cap)
        out[cap] = {"slots": [status(p) for p in ps if p["slot"] in SLOTS],
                    "fallback": [status(p) for p in ps if p["slot"] not in SLOTS],
                    "config": CONFIG["pipelines"][cap]}
    return out


def set_pipeline(cap, slots):
    if cap not in CAPABILITIES:
        raise ValueError("unknown capability")
    clean = []
    for s in (slots or [])[:3]:
        iid, model = str(s.get("integration", "")).strip(), str(s.get("model", "")).strip()
        if not iid and not model:
            continue
        i = CONFIG["integrations"].get(iid)
        if not i:
            raise ValueError(f"unknown integration {iid}")
        if cap not in i.get("capabilities", []):
            raise ValueError(f"{i['name']} does not offer {cap}")
        if not model or len(model) > 200:
            raise ValueError("choose a model for every slot")
        row = {"integration": iid, "model": model}
        if cap == "tts":
            row["voice"] = str(s.get("voice", "")).strip()[:40] or "alloy"
        clean.append(row)
    with _lock:
        _save(pipelines={**_read_state().get("pipelines", {}), cap: clean})
        _reload()
        for n in range(3):
            _health.pop(f"{cap}-{SLOTS[n]}", None)
    return pipelines()


def set_enabled(pid, on):
    with _lock:
        st = _read_state()
        dis = set(st.get("disabled", []))
        (dis.discard if on else dis.add)(pid)
        _save(disabled=sorted(dis))
        _reload()


def reset():
    with _lock:
        if os.path.exists(STATE):
            os.remove(STATE)
        _reload()
        _health.clear()
    return providers()


# ------------------------------------------------------------------ keys (write-only from the console)
_ENV0 = {}   # what the host environment held before a console key replaced it


def _read_secrets():
    try:
        return json.load(open(SECRETS, encoding="utf-8")) if os.path.exists(SECRETS) else {}
    except Exception as e:
        print(f"providers: ignoring unreadable key store: {type(e).__name__}")
        return {}


def _write_secrets(d):
    os.makedirs(os.path.dirname(SECRETS), exist_ok=True)
    tmp = SECRETS + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(d, f)
    os.replace(tmp, SECRETS)


def _apply(name, value):
    _ENV0.setdefault(name, os.environ.get(name))
    os.environ[name] = value


for _n, _v in _read_secrets().items():          # console keys win over the host's, from start-up on
    if NAME_OK.match(_n) and _n not in LOCKED and _v:
        _apply(_n, _v)


def secrets_status():
    """Names only: set or not, where from, and which providers use it. Never a value or part of one."""
    stored = _read_secrets()
    names = {i["key_env"] for i in CONFIG["integrations"].values() if i.get("key_env")} | set(EXTRA_SECRETS) | set(stored)
    out = []
    for n in sorted(names - LOCKED):
        out.append({"name": n, "set": bool(os.environ.get(n)),
                    "source": "console" if n in stored else ("environment" if os.environ.get(n) else None),
                    "used_by": [i["name"] for i in CONFIG["integrations"].values() if i.get("key_env") == n],
                    "note": EXTRA_SECRETS.get(n, "")})
    return out


def set_secret(name, value):
    name, value = (name or "").strip().upper(), (value or "").strip()
    if not NAME_OK.match(name) or name in LOCKED:
        raise ValueError("key name must be capitals, digits and _ (ADMIN_TOKEN is set on the host only)")
    if not value or len(value) > 4096 or any(c in value for c in "\r\n"):
        raise ValueError("paste the key as a single line")
    with _lock:
        d = _read_secrets()
        d[name] = value
        _write_secrets(d)
        _apply(name, value)
        for p in PROVIDERS:                      # a new key deserves a fresh try: close its providers' circuits
            if p.get("key_env") == name:
                _health.pop(p["id"], None)


def clear_secret(name):
    name = (name or "").strip().upper()
    with _lock:
        d = _read_secrets()
        if name in d:
            del d[name]
            _write_secrets(d)
        if name in _ENV0:
            orig = _ENV0.pop(name)
            if orig is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = orig


def _key(p):
    env = p.get("key_env")
    if not env:
        return "none"
    v = os.environ.get(env, "")
    if not v:
        raise NotAvailable(f"{env} is not set")
    return v


_reach = {}   # base_url -> (checked_at, ok)


def _reachable(base):
    """A self-hosted model server is ready only if it answers; checked at most every 30 seconds."""
    at, ok = _reach.get(base, (0, False))
    if time.time() - at > 30:
        try:
            urllib.request.urlopen(base + "/models", timeout=1.5).read(1)
            ok = True
        except Exception:
            ok = False
        _reach[base] = (time.time(), ok)
    return ok


def status(p):
    h = _health.get(p["id"], {})
    ready, why = True, ""
    try:
        _key(p)
    except NotAvailable as e:
        ready, why = False, str(e)
    i = CONFIG["integrations"].get(p.get("integration") or "")
    if ready and i and i.get("self_hosted") and not _reachable(p["base_url"]):
        ready, why = False, f"model server not reachable at {p['base_url']}"
    if ready and p.get("needs"):
        try:
            __import__(p["needs"])
        except Exception:
            ready, why = False, f"python package {p['needs']} not installed"
    return {**{k: v for k, v in p.items()}, "ready": ready, "why_not": why,
            "calls": h.get("calls", 0), "failures": h.get("failures", 0), "last_ms": h.get("last_ms"),
            "last_error": h.get("last_error"), "circuit_open": h.get("open_until", 0) > time.time()}


def run(capability, payload, only=None):
    """Try the capability's enabled providers in order. Returns (result, provider_id) or (None, None)."""
    if capability == "llm" and MODELS_OFF.get():
        tr.event("provider", capability=capability, provider="-", outcome="skipped: models switched off for this run")
        return None, None
    chain = [get(only)] if only else [p for p in providers(capability) if p.get("enabled", True)]
    for p in chain:
        h = _health.setdefault(p["id"], {"calls": 0, "failures": 0, "streak": 0})
        if not only and h.get("open_until", 0) > time.time():
            tr.event("provider", capability=capability, provider=p["id"], outcome="skipped: circuit open")
            continue
        i = CONFIG["integrations"].get(p.get("integration") or "")
        if i and i.get("self_hosted") and not _reachable(p["base_url"]):
            tr.event("provider", capability=capability, provider=p["id"], outcome="not available: model server not reachable")
            continue
        t = time.time()
        try:
            out = ADAPTERS[p["kind"]](p, payload)
            if out in (None, "", b""):
                raise RuntimeError("empty result")
        except NotAvailable as e:
            tr.event("provider", capability=capability, provider=p["id"], outcome=f"not available: {e}")
            continue
        except Exception as e:
            ms = int((time.time() - t) * 1000)
            h.update(calls=h["calls"] + 1, failures=h["failures"] + 1, streak=h["streak"] + 1, last_ms=ms,
                     last_error=f"{type(e).__name__}: {str(e)[:160]}")
            if h["streak"] >= FAIL_LIMIT:
                h["open_until"] = time.time() + COOLDOWN
            _record(p, False, ms, h["last_error"])
            tr.event("provider", capability=capability, provider=p["id"], outcome="failed", ms=ms, error=h["last_error"])
            print(f"provider {p['id']}: {h['last_error']}")
            continue
        ms = int((time.time() - t) * 1000)
        h.update(calls=h["calls"] + 1, streak=0, last_ms=ms, last_error=None, open_until=0)
        _record(p, True, ms)
        tr.event("provider", capability=capability, provider=p["id"], model=p.get("model"), outcome="ok", ms=ms)
        return out, p["id"]
    return None, None


# ------------------------------------------------------------------ adapters
def _note_usage(resp):
    u = getattr(resp, "usage", None)
    _usage_tl.tokens = (getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0) if u else (0, 0)


def _openai(p, timeout=40):
    from openai import OpenAI
    return OpenAI(base_url=p["base_url"], api_key=_key(p), timeout=p.get("timeout", timeout), max_retries=0)


def llm_openai(p, payload):
    out = _openai(p).chat.completions.create(
        model=p["model"], temperature=0, max_tokens=min(payload.get("max_tokens", 900), p.get("max_tokens", 4000)),
        messages=[{"role": "system", "content": payload["system"]}, {"role": "user", "content": payload["user"]}])
    _note_usage(out)
    return out.choices[0].message.content or ""


OCR_PROMPT = ("Transcribe every word in this image exactly as written, line by line. Keep numbers, dates and "
              "currency exactly. Where a word or figure is struck through, write it as [struck through: ...]. "
              "Where text is illegible, write [illegible]. Output only the transcription.")


def ocr_vision(p, payload):
    b64 = base64.b64encode(payload["image"]).decode()
    out = _openai(p, timeout=90).chat.completions.create(
        model=p["model"], temperature=0, max_tokens=2000,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": payload.get("prompt") or OCR_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}])
    _note_usage(out)
    return out.choices[0].message.content or ""


_rapid = None


def ocr_rapid(p, payload):
    """PaddleOCR's PP-OCR models through ONNX (RapidOCR): same models, no paddlepaddle install."""
    global _rapid
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        raise NotAvailable("rapidocr_onnxruntime not installed")
    _rapid = _rapid or RapidOCR()
    result, _ = _rapid(payload["image"])
    return "\n".join(r[1] for r in (result or []))


def ocr_tesseract(p, payload):
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        raise NotAvailable("pytesseract not installed")
    return pytesseract.image_to_string(Image.open(io.BytesIO(payload["image"])), config="--psm 6")


def stt_openai(p, payload):
    f = io.BytesIO(payload["audio"])
    f.name = payload.get("filename", "audio.webm")
    return _openai(p, timeout=60).audio.transcriptions.create(model=p["model"], file=f).text


_whisper = None


def stt_faster_whisper(p, payload):
    global _whisper
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise NotAvailable("faster_whisper not installed")
    _whisper = _whisper or WhisperModel(p.get("model", "base.en"), device="cpu", compute_type="int8")
    segs, _ = _whisper.transcribe(io.BytesIO(payload["audio"]))
    return " ".join(s.text.strip() for s in segs)


def tts_openai(p, payload):
    r = _openai(p, timeout=60).audio.speech.create(model=p["model"], voice=p.get("voice", "alloy"),
                                                   input=payload["text"][:1500], response_format="wav")
    return r.read()


_kokoro = None


def tts_kokoro(p, payload):
    """Kokoro-82M through kokoro-onnx; model files are downloaded once into app/models/."""
    global _kokoro
    try:
        from kokoro_onnx import Kokoro
        import soundfile as sf
    except ImportError:
        raise NotAvailable("kokoro_onnx not installed")
    mdir = os.path.join(HERE, "models")
    model, voices = os.path.join(mdir, "kokoro-v1.0.onnx"), os.path.join(mdir, "voices-v1.0.bin")
    if not (os.path.exists(model) and os.path.exists(voices)):
        raise NotAvailable("Kokoro model files missing in app/models/")
    _kokoro = _kokoro or Kokoro(model, voices)
    samples, rate = _kokoro.create(payload["text"][:1500], voice=p.get("voice", "af_heart"), speed=1.0, lang="en-us")
    buf = io.BytesIO()
    sf.write(buf, samples, rate, format="WAV")
    return buf.getvalue()


def browser(p, payload):
    raise NotAvailable("runs in the user's browser")


ADAPTERS = {"openai_chat": llm_openai, "openai_vision": ocr_vision, "rapidocr": ocr_rapid,
            "tesseract": ocr_tesseract, "openai_stt": stt_openai, "faster_whisper": stt_faster_whisper,
            "openai_tts": tts_openai, "kokoro": tts_kokoro, "browser": browser}
