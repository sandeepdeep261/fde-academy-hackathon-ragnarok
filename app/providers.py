"""Provider registry: every AI capability is an ordered chain of providers, editable from the admin console.

Capabilities
  llm     chat completion (OpenAI-compatible: Groq, OpenRouter, Gemini, Ollama)
  ocr     text from an image (vision model over an OpenAI-compatible API, PaddleOCR via RapidOCR, Tesseract)
  stt     speech to text (Groq Whisper, faster-whisper locally)
  tts     text to speech (Groq TTS, Kokoro-82M locally; the browser speaks when every server voice fails)

Each provider has an order, an enabled flag and a role (primary or fallback). run() tries the enabled
providers of a capability in order; a provider that fails 3 times in a row is skipped for 60 seconds
(circuit breaker). Every attempt is recorded on the current request's trace (tracing.py).

Config: defaults live in config/providers.json (committed). Edits from the admin console are written to
PROVIDERS_STATE (default app/cache/providers.local.json), never to the claims database. Keys are never
stored here: a provider names the environment variable that holds its key.
"""
import base64
import copy
import io
import json
import os
import threading
import time

import tracing as tr

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULTS = os.path.join(HERE, "config", "providers.json")
STATE = os.environ.get("PROVIDERS_STATE", os.path.join(HERE, "cache", "providers.local.json"))
CAPABILITIES = ("llm", "ocr", "stt", "tts")
EDITABLE = ("enabled", "order", "role", "model", "base_url", "key_env", "voice", "timeout")
FAIL_LIMIT, COOLDOWN = 3, 60

_lock = threading.Lock()
_health = {}   # provider id -> {"calls", "failures", "streak", "last_ms", "last_error", "open_until"}


class NotAvailable(Exception):
    """The provider cannot run here (no key, library not installed); try the next one without counting a failure."""


def _load():
    cfg = json.load(open(DEFAULTS, encoding="utf-8"))
    if os.path.exists(STATE):
        try:
            over = json.load(open(STATE, encoding="utf-8"))
            for p in cfg["providers"]:
                p.update({k: v for k, v in over.get(p["id"], {}).items() if k in EDITABLE})
        except Exception as e:
            print(f"providers: ignoring unreadable {STATE}: {e}")
    return cfg


CONFIG = _load()


def providers(capability=None):
    ps = [p for p in CONFIG["providers"] if capability in (None, p["capability"])]
    return sorted(ps, key=lambda p: (p["capability"], p.get("order", 99)))


def get(pid):
    return next((p for p in CONFIG["providers"] if p["id"] == pid), None)


def update(changes):
    """changes: {provider_id: {field: value}}. Only EDITABLE fields change; returns the new list."""
    with _lock:
        for pid, fields in changes.items():
            p = get(pid)
            if not p:
                raise KeyError(pid)
            for k, v in fields.items():
                if k not in EDITABLE:
                    raise ValueError(f"{k} cannot be changed")
                p[k] = v
        over = {p["id"]: {k: p[k] for k in EDITABLE if k in p} for p in CONFIG["providers"]}
        os.makedirs(os.path.dirname(STATE), exist_ok=True)
        json.dump(over, open(STATE, "w", encoding="utf-8"), indent=1)
    return providers()


def reset():
    global CONFIG
    with _lock:
        if os.path.exists(STATE):
            os.remove(STATE)
        CONFIG = _load()
    return providers()


def _key(p):
    env = p.get("key_env")
    if not env:
        return "none"
    v = os.environ.get(env, "")
    if not v:
        raise NotAvailable(f"{env} is not set")
    return v


def status(p):
    h = _health.get(p["id"], {})
    ready, why = True, ""
    try:
        _key(p)
    except NotAvailable as e:
        ready, why = False, str(e)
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
    chain = [get(only)] if only else [p for p in providers(capability) if p.get("enabled", True)]
    for p in chain:
        h = _health.setdefault(p["id"], {"calls": 0, "failures": 0, "streak": 0})
        if not only and h.get("open_until", 0) > time.time():
            tr.event("provider", capability=capability, provider=p["id"], outcome="skipped: circuit open")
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
            tr.event("provider", capability=capability, provider=p["id"], outcome="failed", ms=ms, error=h["last_error"])
            print(f"provider {p['id']}: {h['last_error']}")
            continue
        ms = int((time.time() - t) * 1000)
        h.update(calls=h["calls"] + 1, streak=0, last_ms=ms, last_error=None, open_until=0)
        tr.event("provider", capability=capability, provider=p["id"], model=p.get("model"), outcome="ok", ms=ms)
        return out, p["id"]
    return None, None


# ------------------------------------------------------------------ adapters
def _openai(p, timeout=40):
    from openai import OpenAI
    return OpenAI(base_url=p["base_url"], api_key=_key(p), timeout=p.get("timeout", timeout), max_retries=0)


def llm_openai(p, payload):
    out = _openai(p).chat.completions.create(
        model=p["model"], temperature=0, max_tokens=payload.get("max_tokens", 900),
        messages=[{"role": "system", "content": payload["system"]}, {"role": "user", "content": payload["user"]}])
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


def from_llm_chain_env():
    """Backward compatible: LLM_CHAIN=base|model|KEY,... replaces the llm chain when it is set."""
    spec = os.environ.get("LLM_CHAIN", "")
    links = [m.split("|") for m in spec.split(",") if m.count("|") == 2]
    if not links:
        return
    keep = [p for p in CONFIG["providers"] if p["capability"] != "llm"]
    llms = [{"id": f"llm-env-{i}", "capability": "llm", "kind": "openai_chat", "label": f"{m} (LLM_CHAIN)",
             "base_url": b, "model": m, "key_env": k if k != "NONE" else "", "enabled": True,
             "role": "primary" if i == 0 else "fallback", "order": i + 1, "open_source": True}
            for i, (b, m, k) in enumerate(links)]
    CONFIG["providers"] = keep + llms


from_llm_chain_env()
