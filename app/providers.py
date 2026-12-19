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
import urllib.error
import urllib.request

import tracing as tr
import lstrace

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULTS = os.path.join(HERE, "config", "ai.json")
STATE = os.environ.get("PROVIDERS_STATE", os.path.join(HERE, "cache", "providers.local.json"))
CAPABILITIES = ("llm", "ocr", "stt", "tts")
KIND = {"llm": "openai_chat", "ocr": "openai_vision", "stt": "openai_stt", "tts": "openai_tts"}
SLOTS = ("primary", "secondary", "tertiary")
LOCAL_FIRST = {"llm": False, "ocr": False, "stt": True, "tts": True}   # voice runs on our own server first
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
    ov, off = st.get("overrides", {}), set(st.get("integ_off", []))
    for i in integ.values():
        if i.get("base_url_env") and os.environ.get(i["base_url_env"]):
            i["base_url"] = os.environ[i["base_url_env"]]
        i.update({k: v for k, v in ov.get(i["id"], {}).items() if k in ("name", "base_url", "headers") and v is not None})
        i["off"] = i["id"] in off
        i["models"] = st.get("models", {}).get(i["id"], [])
        i["models_at"] = st.get("models_at", {}).get(i["id"])
    pipes = {c: st.get("pipelines", {}).get(c, d["pipelines"].get(c, [])) for c in CAPABILITIES}
    return {"integrations": integ, "pipelines": pipes, "local": d["local"], "disabled": set(st.get("disabled", [])),
            "local_first": {**LOCAL_FIRST, **st.get("local_first", {})}, "added": set(st.get("added", [])), "removed": set(st.get("removed", [])), "ref_prices": d.get("reference_prices", {})}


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
                 "open_source": bool(i.get("self_hosted")), "headers": i.get("headers") or {}, "integ_off": i["off"]}
            if cap == "tts":
                p["voice"] = slot.get("voice") or "alloy"
            out.append(p)
        first = CONFIG["local_first"].get(cap)
        for n, l in enumerate([l for l in CONFIG["local"] if l["capability"] == cap]):
            order = 90 + n if l["kind"] == "browser" else ((-10 + n) if first else 10 + n)
            p = {**l, "slot": "open-source fallback", "role": "fallback", "order": order, "enabled": l["id"] not in CONFIG["disabled"]}
            if l.get("integration"):
                i = CONFIG["integrations"][l["integration"]]
                p.update(base_url=i["base_url"], key_env=i.get("key_env", ""), headers=i.get("headers") or {}, integ_off=i["off"])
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
def _is_added(i):
    if i["id"] in CONFIG["removed"]:
        return False
    env = i.get("key_env", "")
    used = any(sl.get("integration") == i["id"] for c in CAPABILITIES for sl in CONFIG["pipelines"][c][:3])
    return bool(i.get("custom") or i["id"] in CONFIG["added"] or (env and os.environ.get(env)) or used or i.get("self_hosted"))


def _key_hint(env):
    v = os.environ.get(env, "") if env else ""
    return ("••••" + v[-4:]) if len(v) >= 16 else ("••••" if v else "")


def integrations():
    st = _read_state()
    kmeta, ptests = st.get("key_meta", {}), st.get("provider_tests", {})
    out = []
    for i in CONFIG["integrations"].values():
        env = i.get("key_env", "")
        connected = (not env) or bool(os.environ.get(env))
        used = [f"{SLOTS[n]} {c}" for c in CAPABILITIES for n, s in enumerate(CONFIG["pipelines"][c][:3]) if s.get("integration") == i["id"]]
        used += [f"open-source fallback {l['capability']}" for l in CONFIG["local"] if l.get("integration") == i["id"]]
        meta = st.get("models_meta", {}).get(i["id"], {})
        out.append({k: v for k, v in i.items() if k != "models"} | {
            "connected": connected, "key_set": bool(env and os.environ.get(env)), "key_hint": _key_hint(env),
            "key_updated": kmeta.get(env, {}).get("at") if env else None,
            "key_source": _key_source(env), "models_count": len(i.get("models", [])),
            "vision_count": sum(1 for m in meta.values() if m.get("vision") is True),
            "used_in": used, "added": _is_added(i), "last_test": ptests.get(i["id"])})
    return sorted(out, key=lambda x: (not x["used_in"], not x["connected"], x["custom"], x["name"].lower()))


def templates():
    """The catalog the Add provider drawer offers: every built-in provider plus Custom."""
    return [{"id": i["id"], "name": i["name"], "base_url": i["base_url"], "key_env": i.get("key_env", ""), "docs": i.get("docs"),
             "blurb": i.get("blurb", ""), "capabilities": i["capabilities"], "self_hosted": bool(i.get("self_hosted")),
             "added": _is_added(i), "prices": "provider" if i["id"] == "openrouter" else ("free" if i.get("self_hosted") else "reference")}
            for i in _defaults_integrations()]


def _defaults_integrations():
    return [CONFIG["integrations"][i["id"]] for i in _defaults()["integrations"] if i["id"] in CONFIG["integrations"]]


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
    """Custom providers are deleted; built-in ones go back to the catalog. Either way their console key and
    pipeline stages are cleared."""
    i = CONFIG["integrations"].get(iid)
    if not i:
        raise ValueError("no such provider")
    if i.get("key_env") and i["key_env"] in _read_secrets() and not any(
            o.get("key_env") == i["key_env"] for o in CONFIG["integrations"].values() if o["id"] != iid):
        clear_secret(i["key_env"])
    with _lock:
        st = _read_state()
        pipes = {c: [s for s in CONFIG["pipelines"][c] if s.get("integration") != iid] for c in CAPABILITIES}
        changes = {"pipelines": pipes, "added": [x for x in st.get("added", []) if x != iid]}
        if i.get("custom"):
            changes["custom_integrations"] = [c for c in st.get("custom_integrations", []) if c["id"] != iid]
        else:
            changes["removed"] = sorted(set(st.get("removed", [])) | {iid})
        _save(**changes)
        _reload()


def _clean_headers(h):
    out = {}
    for k, v in (h or {}).items():
        k, v = str(k).strip(), str(v).strip()
        if not k:
            continue
        if not re.match(r"^[A-Za-z0-9-]{1,64}$", k) or len(v) > 512 or any(c in v for c in "\r\n"):
            raise ValueError(f"header {k!r} is not valid")
        if k.lower() in ("authorization", "x-api-key"):
            raise ValueError("put the key in the API key field, not in a header")
        out[k] = v
    return out


def save_provider(spec, iid=None):
    """Add or edit a provider from the drawer: template or custom, name, base URL, key, extra headers."""
    name = str(spec.get("name", "")).strip()
    base = str(spec.get("base_url", "")).strip().rstrip("/")
    key = str(spec.get("key", "") or "").strip()
    headers = _clean_headers(spec.get("headers"))
    if base and not re.match(r"^https?://[^\s/]+", base):
        raise ValueError("base URL must start with http:// or https://")
    template = iid or spec.get("template") or "custom"
    if template == "custom":
        if not name or not base:
            raise ValueError("name and base URL are required")
        slug = re.sub(r"[^A-Z0-9]+", "_", name.upper()).strip("_")[:30] or "CUSTOM"
        iid = add_integration({"name": name, "base_url": base, "key_env": f"{slug}_API_KEY" if key else "",
                               "capabilities": spec.get("capabilities") or ["llm"]})
    elif template not in CONFIG["integrations"]:
        raise ValueError("unknown provider")
    else:
        iid = template
    i = CONFIG["integrations"][iid]
    with _lock:
        st = _read_state()
        ov = st.get("overrides", {})
        if i.get("custom"):
            custom = st.get("custom_integrations", [])
            for c in custom:
                if c["id"] == iid:
                    c.update(name=name or c["name"], base_url=base or c["base_url"], headers=headers)
                    if spec.get("capabilities"):
                        c["capabilities"] = [x for x in spec["capabilities"] if x in CAPABILITIES] or c["capabilities"]
            _save(custom_integrations=custom)
        else:
            d = next(x for x in _defaults()["integrations"] if x["id"] == iid)
            ov[iid] = {"name": name if name and name != d["name"] else None,
                       "base_url": base if base and base != d["base_url"] else None, "headers": headers}
            _save(overrides=ov, added=sorted(set(st.get("added", [])) | {iid}),
                  removed=[x for x in st.get("removed", []) if x != iid])
        _reload()
    i = CONFIG["integrations"][iid]
    if key:
        if not i.get("key_env"):   # a custom provider that had no key until now
            with _lock:
                st = _read_state()
                custom = st.get("custom_integrations", [])
                for c in custom:
                    if c["id"] == iid:
                        c["key_env"] = re.sub(r"[^A-Z0-9]+", "_", c["name"].upper()).strip("_")[:30] + "_API_KEY"
                _save(custom_integrations=custom)
                _reload()
            i = CONFIG["integrations"][iid]
        set_secret(i["key_env"], key)
    try:
        fetch_models(iid)
    except ValueError:
        pass
    return iid


def set_provider_on(iid, on):
    if iid not in CONFIG["integrations"]:
        raise ValueError("no such provider")
    with _lock:
        off = set(_read_state().get("integ_off", []))
        off = off - {iid} if on else off | {iid}
        _save(integ_off=sorted(off))
        _reload()


_VISION_HINT = re.compile(r"vision|-vl|vl-|gpt-4o|gpt-4\.1|gpt-5|claude|gemini|pixtral|llama-4|grok-4|grok-2-vision|gemma-3|llava|qwen2\.5vl|mistral-medium|mistral-small-3", re.I)


def _list_models(base, key, headers=None):
    """GET {base}/models. Returns (http_status, {model_id: meta}) and raises on a network failure."""
    h = {"Accept": "application/json", "User-Agent": "lanesure-console", **(headers or {})}
    if key:
        h["Authorization"] = f"Bearer {key}"
    if "anthropic.com" in base:
        h.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
    req = urllib.request.Request(base.rstrip("/") + "/models", headers=h)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            data, code = json.load(r), r.status
    except urllib.error.HTTPError as e:
        return e.code, {}
    rows = data.get("data", data.get("models", [])) if isinstance(data, dict) else data
    meta = {}
    for m in rows or []:
        if not isinstance(m, dict):
            m = {"id": str(m)}
        mid = re.sub(r"^models/", "", m.get("id") or m.get("name") or "")
        if not mid:
            continue
        pr, arch = m.get("pricing") or {}, m.get("architecture") or {}
        row = {"ctx": m.get("context_length") or m.get("context_window") or m.get("max_context_length") or m.get("inputTokenLimit"),
               "name": m.get("display_name") or m.get("name") or mid}
        try:   # OpenRouter publishes prices per token; we keep them per million tokens
            pin, pout = round(float(pr["prompt"]) * 1e6, 4), round(float(pr["completion"]) * 1e6, 4)
            if pin >= 0 and pout >= 0:   # OpenRouter's routers publish -1: the price depends on the model it picks
                row["in"], row["out"] = pin, pout
        except (KeyError, TypeError, ValueError):
            pass
        mods = arch.get("input_modalities") or ([arch["modality"].split("->")[0]] if arch.get("modality") else None)
        if mods:
            row["vision"] = any("image" in x for x in mods)
        else:
            row["vision"] = "likely" if _VISION_HINT.search(mid) else None
        meta[mid] = row
    return code, meta


def fetch_models(iid):
    """Asks the service which models it offers (GET {base}/models) and keeps the list, prices and image support."""
    i = CONFIG["integrations"].get(iid)
    if not i:
        raise ValueError("no such integration")
    env = i.get("key_env", "")
    key = os.environ.get(env, "") if env else ""
    if env and not key:
        raise ValueError(f"save the API key first")
    try:
        code, meta = _list_models(i["base_url"], key, i.get("headers"))
    except Exception as e:
        raise ValueError(f"could not reach {i['base_url']}: {type(e).__name__}")
    if code in (401, 403):
        raise ValueError(f"the provider rejected the key (HTTP {code})")
    if code != 200 or not meta:
        raise ValueError(f"no models listed (HTTP {code})")
    ids = sorted(meta)[:3000]
    with _lock:
        st = _read_state()
        _save(models={**st.get("models", {}), iid: ids}, models_at={**st.get("models_at", {}), iid: int(time.time())},
              models_meta={**st.get("models_meta", {}), iid: {k: meta[k] for k in ids}})
        _reload()
    return ids


SAMPLE_CLAUSE = ("LaneSure Private Car Policy, clause 7.2: Theft of the vehicle must be reported to the police and to "
                 "LaneSure within 48 hours of discovery. The claim needs the FIR, both keys and the RC book.")
SAMPLE_Q = "Within how many hours must a theft be reported to LaneSure? Answer in one sentence and cite the clause."
SAMPLE_OCR = ("CL-26-0001184", "45,250", "12-03-2026")


def _sample_image():
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (760, 230), "white")
    d = ImageDraw.Draw(img)
    try:
        f = ImageFont.truetype("DejaVuSans.ttf", 30)
    except Exception:
        try:
            f = ImageFont.truetype("arial.ttf", 30)
        except Exception:
            f = ImageFont.load_default()
    for n, line in enumerate(["LaneSure garage estimate", f"Claim no: {SAMPLE_OCR[0]}", f"Estimate total: Rs {SAMPLE_OCR[1]}",
                              f"Date of loss: {SAMPLE_OCR[2]}"]):
        d.text((24, 18 + n * 50), line, fill="black", font=f)
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


def _cheapest_chat_model(iid, models):
    i = CONFIG["integrations"][iid]
    pref = i.get("suggested", {}).get("llm", [])
    for m in pref:
        if m in models or not models:
            return m
    priced = sorted((price_of(iid, m)[0] + price_of(iid, m)[1], m) for m in models if price_of(iid, m)[2] != "unknown")
    return priced[0][1] if priced else (sorted(models)[0] if models else None)


def _test_candidates(tid, meta):
    """Models to try for the sample question: the cheapest paid ones the provider suggests first (free models are
    often rate limited), then free ones, then the cheapest listed."""
    i = CONFIG["integrations"].get(tid) or {}
    sug = [m for m in i.get("suggested", {}).get("llm", []) if m in meta or not meta]
    pipe = [s["model"] for s in CONFIG["pipelines"]["llm"] if s.get("integration") == tid and (s["model"] in meta or not meta)]
    def cost(m):
        r = meta.get(m, {})
        return (r.get("in", 99) or 0) + (r.get("out", 99) or 0) if "in" in r else 50
    paid = sorted([m for m in dict.fromkeys(pipe + sug) if not m.endswith(":free")], key=cost)
    free = [m for m in dict.fromkeys(pipe + sug) if m.endswith(":free")]
    rest = sorted([m for m in meta if m not in paid and m not in free and "in" in meta[m] and meta[m]["in"] > 0
                   and not re.search(r"embed|whisper|tts|audio|image-gen|guard|rerank|moderation", m, re.I)], key=cost)[:2]
    return list(dict.fromkeys(paid + free + rest)) or sorted(meta)[:2]


def connection_test(spec=None, iid=None):
    """The drawer's checklist: reach the base URL, key accepted, models found, answer a sample claims question."""
    if iid:
        i = CONFIG["integrations"].get(iid)
        if not i:
            raise ValueError("no such provider")
        base, headers = i["base_url"], i.get("headers") or {}
        key = os.environ.get(i.get("key_env", ""), "") if i.get("key_env") else ""
        tid = iid
    else:
        tpl = CONFIG["integrations"].get(spec.get("template") or "")
        base = (spec.get("base_url") or (tpl or {}).get("base_url") or "").strip().rstrip("/")
        headers = _clean_headers(spec.get("headers"))
        key = (spec.get("key") or "").strip() or (os.environ.get(tpl.get("key_env", ""), "") if tpl and tpl.get("key_env") else "")
        tid = tpl["id"] if tpl else "custom"
        if not re.match(r"^https?://[^\s/]+", base):
            raise ValueError("base URL must start with http:// or https://")
    steps = [{"step": "Reach the base URL"}, {"step": "Key accepted"}, {"step": "Models found"}, {"step": "Answer a sample claims question"}]
    def done(n, ok, detail):
        steps[n].update(ok=ok, detail=detail)
    t = time.time()
    try:
        code, meta = _list_models(base, key, headers)
        done(0, True, f"answered in {int((time.time() - t) * 1000)} ms")
    except Exception as e:
        done(0, False, f"{type(e).__name__}: {str(e)[:100]}")
        return {"ok": False, "steps": steps}
    if code in (401, 403):
        done(1, False, f"rejected (HTTP {code})" if key else "this provider needs a key")
        return {"ok": False, "steps": steps}
    done(1, True, "accepted" if key else "no key needed")
    if code != 200 or not meta:
        done(2, False, f"no models listed (HTTP {code})")
        return {"ok": False, "steps": steps}
    vis = sum(1 for m in meta.values() if m.get("vision") is True)
    done(2, True, f"{len(meta)} models" + (f", {vis} read images" if vis else ""))
    cands = _test_candidates(tid, meta)
    tried = []
    for model in cands[:4]:
        t = time.time()
        try:
            from openai import OpenAI
            out = OpenAI(base_url=base, api_key=key or "none", timeout=45, max_retries=0, default_headers=headers or None
                         ).chat.completions.create(model=model, temperature=0, max_tokens=300, messages=[
                             {"role": "system", "content": "Answer only from this clause.\n" + SAMPLE_CLAUSE}, {"role": "user", "content": SAMPLE_Q}])
            text = (out.choices[0].message.content or "").strip()
            if not text:
                tried.append(f"{model}: empty reply")
                continue
            done(3, "48" in text, f"{model} · {int((time.time() - t) * 1000)} ms · {text[:90]}" +
                 (f" (first tried: {'; '.join(tried)})" if tried else ""))
            break
        except Exception as e:
            msg = str(e)
            tried.append(f"{model}: {'rate limited' if '429' in msg else type(e).__name__ + ' ' + msg[:60]}")
            if "401" in msg or "403" in msg:
                break
    else:
        done(3, False, "; ".join(tried) or "no chat model to try")
    if steps[3].get("ok") is None:
        done(3, False, "; ".join(tried))
    res = {"ok": all(x.get("ok") for x in steps), "steps": steps, "at": int(time.time())}
    if iid:
        with _lock:
            st = _read_state()
            _save(provider_tests={**st.get("provider_tests", {}), iid: {"ok": res["ok"], "at": res["at"]}})
    return res


def test_model(iid, model):
    """Runs one model on a sample claims question, or on a sample garage estimate image if it reads images."""
    i = CONFIG["integrations"].get(iid)
    if not i or not model:
        raise ValueError("unknown provider or model")
    meta = _read_state().get("models_meta", {}).get(iid, {}).get(model, {})
    vision = meta.get("vision") in (True, "likely") or model in i.get("suggested", {}).get("ocr", [])
    p = {"id": f"test-{iid}", "capability": "ocr" if vision else "llm", "kind": "openai_vision" if vision else "openai_chat",
         "integration": iid, "label": f"{i['name']} · {model}", "slot": "model test", "base_url": i["base_url"], "model": model,
         "key_env": i.get("key_env", ""), "headers": i.get("headers") or {}, "timeout": 60, "max_tokens": 400}
    t = time.time()
    try:
        if vision:
            text = ocr_vision(p, {"image": _sample_image()})
            hits = sum(1 for x in SAMPLE_OCR if x in text)
            verdict = "right" if hits == 3 else ("partly right" if hits else "wrong")
            detail = f"read {hits} of 3 fields from a sample garage estimate"
        else:
            text = llm_openai(p, {"system": "Answer only from this clause.\n" + SAMPLE_CLAUSE, "user": SAMPLE_Q, "max_tokens": 400})
            verdict = "right" if "48" in text else ("wrong" if text.strip() else "failed")
            detail = text.strip()[:120] or "empty reply: a thinking model may have spent its token budget thinking"
        ms = int((time.time() - t) * 1000)
        _record(p, True, ms)
    except Exception as e:
        ms = int((time.time() - t) * 1000)
        _record(p, False, ms, f"{type(e).__name__}: {str(e)[:120]}")
        verdict, detail = "failed", f"{type(e).__name__}: {str(e)[:120]}"
    row = {"verdict": verdict, "detail": detail, "ms": ms, "kind": "image" if vision else "chat", "at": int(time.time())}
    with _lock:
        st = _read_state()
        tests = st.get("model_tests", {})
        tests.setdefault(iid, {})[model] = row
        _save(model_tests=tests)
    return row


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
        return float(p["in"]), float(p["out"]), "set by you"
    m = st.get("models_meta", {}).get(iid, {}).get(model, {})
    if "in" in m and m["in"] >= 0 and m["out"] >= 0:
        return m["in"], m["out"], "provider"
    for prefix, pin, pout in sorted(CONFIG["ref_prices"].get(iid, []), key=lambda r: -len(r[0])):
        if model.lower().startswith(prefix.lower()):
            return float(pin), float(pout), "reference"
    return 0.0, 0.0, "unknown"


def _tokens_per_answer():
    """Average tokens per successful chat call from the ledger; a typical retrieval answer until there is data."""
    rows = [r for r in _ledger if r["ok"] and r["cap"] == "llm" and r["in"]]
    if len(rows) >= 3:
        return sum(r["in"] for r in rows) / len(rows), sum(r["out"] for r in rows) / len(rows), True
    return 1800, 250, False


def catalog():
    st = _read_state()
    tin, tout, measured = _tokens_per_answer()
    tests = st.get("model_tests", {})
    rows = []
    for i in CONFIG["integrations"].values():
        if not _is_added(i) or not set(i["capabilities"]) & {"llm", "ocr"}:
            continue
        meta, prices = st.get("models_meta", {}).get(i["id"], {}), st.get("prices", {}).get(i["id"], {})
        names = list(dict.fromkeys([m for c in ("llm", "ocr") for m in i.get("suggested", {}).get(c, [])] + list(prices) + i.get("models", [])))
        used = {}
        for c in ("llm", "ocr"):
            for n, sl in enumerate(CONFIG["pipelines"][c][:3]):
                if sl.get("integration") == i["id"]:
                    used.setdefault(sl["model"], []).append(f"{('Chat' if c == 'llm' else 'OCR')} {SLOTS[n]}")
        for m in names:
            pin, pout, src = price_of(i["id"], m)
            mm = meta.get(m, {})
            vision = mm.get("vision")
            if vision is None and m in i.get("suggested", {}).get("ocr", []):
                vision = "likely"
            per = (tin * pin + tout * pout) / 1e6
            rows.append({"integration": i["id"], "provider": i["name"], "model": m, "name": mm.get("name") or m, "ctx": mm.get("ctx"),
                         "vision": vision, "in": pin, "out": pout, "price_source": src, "per_answer": round(per, 6),
                         "per_1k": round(per * 1000, 4), "test": tests.get(i["id"], {}).get(m), "used_in": used.get(m, []),
                         "listed": m in meta, "provider_off": i["off"], "connected": (not i.get("key_env")) or bool(os.environ.get(i["key_env"])),
                         "caps": ["llm", "ocr"]})
    return {"models": rows, "voice": voice_catalog(tests), "tokens_per_answer": {"in": int(tin), "out": int(tout), "measured": measured}}


# reference prices for speech, in US$ per minute of audio (stt) or per minute of speech produced (tts)
VOICE_PRICES = {("groq", "whisper-large-v3"): 0.111 / 60, ("groq", "whisper-large-v3-turbo"): 0.04 / 60,
                ("openai", "whisper-1"): 0.006, ("openai", "gpt-4o-mini-tts"): 0.015}
VOICE_SECONDS = {"stt": 10, "tts": 15}   # a typical spoken question, a typical answer read aloud
VOICE_NAMES = {"stt": "Speech to text", "tts": "Text to speech"}


def voice_catalog(tests=None):
    """Speech-to-text and text-to-speech models of every added provider, for the voice pipelines' model picker."""
    rows = []
    for i in CONFIG["integrations"].values():
        caps = [c for c in ("stt", "tts") if c in i["capabilities"]]
        if not caps or not _is_added(i) or i.get("self_hosted"):
            continue
        for c in caps:
            used = {}
            for n, sl in enumerate(CONFIG["pipelines"][c][:3]):
                if sl.get("integration") == i["id"]:
                    used.setdefault(sl["model"], []).append(f"{VOICE_NAMES[c]} {SLOTS[n]}")
            for m in dict.fromkeys(i.get("suggested", {}).get(c, []) + [sl["model"] for sl in CONFIG["pipelines"][c] if sl.get("integration") == i["id"]]):
                pm = VOICE_PRICES.get((i["id"], m))
                rows.append({"integration": i["id"], "provider": i["name"], "model": m, "name": m, "caps": [c],
                             "per_answer": round(pm * VOICE_SECONDS[c] / 60, 6) if pm is not None else None,
                             "price_source": "reference" if pm is not None else "unknown", "vision": None,
                             "test": (tests or {}).get(i["id"], {}).get(m), "used_in": used.get(m, []),
                             "provider_off": i["off"], "connected": (not i.get("key_env")) or bool(os.environ.get(i["key_env"]))})
    return rows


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
                    "config": CONFIG["pipelines"][cap], "local_first": bool(CONFIG["local_first"].get(cap))}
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


def set_local_first(cap, on):
    """Open-source first: our own engines run before the cloud stages; the browser stays last."""
    if cap not in CAPABILITIES:
        raise ValueError("unknown capability")
    with _lock:
        st = _read_state()
        _save(local_first={**st.get("local_first", {}), cap: bool(on)})
        _reload()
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
        st = _read_state()
        _save(key_meta={**st.get("key_meta", {}), name: {"at": int(time.time())}})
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
    if ready and p.get("integ_off"):
        ready, why = False, "provider switched off"
    if ready and i and i.get("self_hosted") and not _reachable(p["base_url"]):
        ready, why = False, f"model server not reachable at {p['base_url']}"
    if ready and p.get("needs"):
        try:
            __import__(p["needs"])
        except Exception:
            ready, why = False, f"python package {p['needs']} not installed"
    extra = {}
    if p.get("kind") == "ollama_chat":
        inst = ollama_models(p) if ready else []
        extra = {"installed": inst, "model": _ollama_pick(p) if inst else p.get("model")}
        if ready and not inst:
            ready, why = False, "no model installed in Ollama"
    return {**{k: v for k, v in p.items()}, **extra, "ready": ready, "why_not": why,
            "calls": h.get("calls", 0), "failures": h.get("failures", 0), "last_ms": h.get("last_ms"),
            "last_error": h.get("last_error"), "circuit_open": h.get("open_until", 0) > time.time()}


def cloud_ready(capability="llm"):
    """True when a cloud (not self-hosted) provider in the pipeline is ready to answer."""
    return not MODELS_OFF.get() and any(p.get("enabled", True) and not p.get("open_source") and status(p)["ready"]
                                        and not status(p)["circuit_open"] for p in providers(capability))


def run(capability, payload, only=None, cloud_only=False):
    """Try the capability's enabled providers in order. Returns (result, provider_id) or (None, None).
    cloud_only skips self-hosted models (for quick extra calls such as understanding a question)."""
    if capability == "llm" and MODELS_OFF.get():
        tr.event("provider", capability=capability, provider="-", outcome="skipped: models switched off for this run")
        return None, None
    chain = [get(only)] if only else [p for p in providers(capability) if p.get("enabled", True)]
    if cloud_only:
        chain = [p for p in chain if not p.get("open_source")]
    for p in chain:
        h = _health.setdefault(p["id"], {"calls": 0, "failures": 0, "streak": 0})
        if not only and h.get("open_until", 0) > time.time():
            tr.event("provider", capability=capability, provider=p["id"], outcome="skipped: circuit open")
            continue
        if p.get("integ_off"):
            tr.event("provider", capability=capability, provider=p["id"], outcome="skipped: provider switched off")
            continue
        i = CONFIG["integrations"].get(p.get("integration") or "")
        if i and i.get("self_hosted") and not _reachable(p["base_url"]):
            tr.event("provider", capability=capability, provider=p["id"], outcome="not available: model server not reachable")
            continue
        t = time.time()
        try:
            out = lstrace.model_call(p, payload, ADAPTERS[p["kind"]])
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


def try_pipeline(cap, question=None, image=None):
    """Runs a sample through the saved pipeline, stage by stage, as a live request would, and reports each stage."""
    if cap not in ("llm", "ocr"):
        raise ValueError("only the chat and OCR pipelines can be tried here")
    if cap == "llm":
        q = (question or "").strip()[:500] or SAMPLE_Q
        payload = {"system": "Answer only from this clause.\n" + SAMPLE_CLAUSE, "user": q, "max_tokens": 400}
    else:
        payload = {"image": image or _sample_image()}
    steps, answer, by, t_all = [], None, None, time.time()
    for p in providers(cap):
        row = {"id": p["id"], "slot": p.get("slot"), "label": p.get("label"), "model": p.get("model") or p.get("kind")}
        stt = status(p)
        if not p.get("enabled", True):
            steps.append({**row, "outcome": "skipped", "detail": "switched off"}); continue
        if p.get("kind") == "browser":
            continue
        if not stt["ready"]:
            steps.append({**row, "outcome": "skipped", "detail": stt["why_not"]}); continue
        if stt["circuit_open"]:
            steps.append({**row, "outcome": "skipped", "detail": "paused after repeated failures"}); continue
        if p.get("kind") == "ollama_chat":
            row["model"] = stt.get("model")
        t = time.time()
        try:
            out = ADAPTERS[p["kind"]](p, dict(payload))
            if not out:
                raise RuntimeError("empty reply")
            ms = int((time.time() - t) * 1000)
            _record(p, True, ms)
            steps.append({**row, "outcome": "answered", "ms": ms})
            answer, by = out, p["id"]
            break
        except NotAvailable as e:
            steps.append({**row, "outcome": "skipped", "detail": str(e)})
        except Exception as e:
            ms = int((time.time() - t) * 1000)
            _record(p, False, ms, f"{type(e).__name__}: {str(e)[:120]}")
            steps.append({**row, "outcome": "failed", "ms": ms, "detail": f"{type(e).__name__}: {str(e)[:160]}"})
    verdict = None
    if answer and cap == "ocr" and image is None:
        hits = sum(1 for x in SAMPLE_OCR if x in answer)
        verdict = "right" if hits == 3 else ("partly right" if hits else "wrong")
    if answer and cap == "llm" and not question:
        verdict = "right" if "48" in answer else "wrong"
    return {"steps": steps, "answer": (answer or "")[:2000], "answered_by": by, "ms": int((time.time() - t_all) * 1000),
            "verdict": verdict, "question": payload.get("user")}


# ------------------------------------------------------------------ adapters
def _note_usage(resp):
    u = getattr(resp, "usage", None)
    _usage_tl.tokens = (getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0) if u else (0, 0)


def _openai(p, timeout=40):
    from openai import OpenAI
    return OpenAI(base_url=p["base_url"], api_key=_key(p), timeout=p.get("timeout", timeout), max_retries=0,
                  default_headers=p.get("headers") or None)


_tags = {}   # ollama host -> (checked_at, [(name, size)])


def _ollama_host(p):
    return re.sub(r"/v1/?$", "", p["base_url"].rstrip("/"))


def ollama_models(p):
    """Installed local chat models, smallest first (cloud-proxied and embedding models left out)."""
    host = _ollama_host(p)
    at, rows = _tags.get(host, (0, []))
    if time.time() - at > 30:
        try:
            with urllib.request.urlopen(host + "/api/tags", timeout=3) as r:
                rows = sorted(((m["name"], m.get("size", 0)) for m in json.load(r).get("models", [])
                               if m.get("size", 0) > 0 and not re.search(r"embed|cloud|bge|nomic|minilm", m["name"], re.I)), key=lambda x: x[1])
        except Exception:
            rows = []
        _tags[host] = (time.time(), rows)
    return [n for n, _ in rows]


def _ollama_pick(p):
    chosen = _read_state().get("local_models", {}).get(p["id"]) or p.get("model")
    installed = ollama_models(p)
    if chosen in installed or not installed:
        return chosen
    return installed[0]


def llm_ollama(p, payload):
    """The open-source fallback: whichever model is installed in Ollama on our server, with thinking off so a
    reasoning model answers in seconds rather than minutes."""
    model = _ollama_pick(p)
    if not model:
        raise NotAvailable("no model installed in Ollama")
    user = payload["user"]
    if "\nCONTEXT:\n" in user:   # on a CPU the prompt is the slow part: keep the best passages, shortened
        head, ctx = user.split("\nCONTEXT:\n", 1)
        parts = re.split(r"\n\n(?=\[\d+\] )", ctx)[:p.get("max_passages", 3)]
        user = head + "\nCONTEXT:\n" + "\n\n".join(x[:p.get("passage_chars", 600)] for x in parts)
    body = {"model": model, "stream": False, "think": False, "keep_alive": "24h",
            "options": {"temperature": 0, "num_predict": min(payload.get("max_tokens", 900), p.get("max_tokens", 700))},
            "messages": [{"role": "system", "content": payload["system"]}, {"role": "user", "content": user}]}
    def call(b):
        req = urllib.request.Request(_ollama_host(p) + "/api/chat", data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=p.get("timeout", 90)) as r:
            return json.load(r)
    try:
        out = call(body)
    except urllib.error.HTTPError as e:
        if e.code == 400:            # an older Ollama, or a model without a thinking switch
            body.pop("think")
            out = call(body)
        else:
            raise
    _usage_tl.tokens = (out.get("prompt_eval_count", 0) or 0, out.get("eval_count", 0) or 0)
    return (out.get("message") or {}).get("content", "")


def warm_local():
    """Load the open-source model into memory in the background, so the first question is not kept waiting."""
    def go():
        for p in PROVIDERS:
            if p.get("kind") == "ollama_chat" and not p.get("integ_off"):
                try:
                    m = _ollama_pick(p)
                    if m:
                        req = urllib.request.Request(_ollama_host(p) + "/api/generate", headers={"Content-Type": "application/json"},
                                                     data=json.dumps({"model": m, "keep_alive": "24h", "prompt": ""}).encode())
                        urllib.request.urlopen(req, timeout=300).read()
                except Exception:
                    pass
    threading.Thread(target=go, daemon=True).start()


def set_local_model(pid, model):
    p = get(pid)
    if not p or p.get("kind") != "ollama_chat":
        raise ValueError("only the Ollama fallback has a model to choose")
    if model and model not in ollama_models(p):
        raise ValueError(f"{model} is not installed in Ollama: run 'ollama pull {model}' on the server")
    with _lock:
        st = _read_state()
        _save(local_models={**st.get("local_models", {}), pid: model})
        _reload()
    warm_local()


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
    # the prompt steers a multilingual Whisper to write mixed Hindi-English speech in Roman script, as people type it
    return _openai(p, timeout=60).audio.transcriptions.create(model=p["model"], file=f, prompt=STT_PROMPT_MIXED).text


_whisper = None


STT_PROMPT = ("LaneSure motor insurance claims. Claim CL-26-0001184, customer CU-11738, policy, RC book, FIR, "
              "surveyor, garage, cashless, reimbursement, IDV, NCB, deductible, zero depreciation, total loss.")


STT_PROMPT_MIXED = (STT_PROMPT + " Hinglish in Roman script: Mera claim CL-26-0001184 ka status kya hai? "
                    "Tyre pe depreciation kitna katega agar Nil Dep hai? Garage G-114 pe cashless milega kya?")


def stt_faster_whisper(p, payload):
    """Local speech to text. A transcript it is not sure of is passed on (NotAvailable), so the next stage or the
    browser's recogniser answers instead of a wrong question reaching the assistant."""
    global _whisper
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise NotAvailable("faster_whisper not installed")
    _whisper = _whisper or WhisperModel(p.get("model", "small.en"), device="cpu", compute_type="int8")
    segs, _ = _whisper.transcribe(io.BytesIO(payload["audio"]), language="en", beam_size=5, vad_filter=True,
                                  initial_prompt=STT_PROMPT, condition_on_previous_text=False)
    segs = list(segs)
    text = " ".join(s.text.strip() for s in segs).strip()
    if not segs or not text:
        raise NotAvailable("no speech heard")
    conf = sum(s.avg_logprob for s in segs) / len(segs)
    silent = max(s.no_speech_prob for s in segs)
    tr.event("stt", provider=p["id"], confidence=round(conf, 2), no_speech=round(silent, 2), text=text[:120])
    if conf < -0.85 or silent > 0.7:
        raise NotAvailable(f"not confident (avg log-prob {conf:.2f}): {text[:60]!r}")
    return text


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


ADAPTERS = {"openai_chat": llm_openai, "ollama_chat": llm_ollama, "openai_vision": ocr_vision, "rapidocr": ocr_rapid,
            "tesseract": ocr_tesseract, "openai_stt": stt_openai, "faster_whisper": stt_faster_whisper,
            "openai_tts": tts_openai, "kokoro": tts_kokoro, "browser": browser}
