"""Free models behind one call, tried in the order of the llm chain in providers.py, with a disk cache of answers so that
repeated runs do not spend the small free quotas."""
import hashlib
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(HERE, "cache", "llm.json")
_cache = {}
try:
    _cache = json.load(open(CACHE_PATH, encoding="utf-8"))
except Exception:
    pass
import lstrace
import providers


def chain():
    """The enabled LLM providers, in the order the admin console set."""
    return [p for p in providers.providers("llm") if p.get("enabled", True)]


def available():
    if providers.MODELS_OFF.get():
        return False
    return any(providers.status(p)["ready"] for p in chain())


@lstrace.traceable("model pipeline", run_type="llm", process_inputs=lstrace.chat_inputs, process_outputs=lstrace.chat_outputs)
def complete(system, user, max_tokens=900, cloud_only=False):
    if providers.MODELS_OFF.get():      # scorecard "without AI": no model, and no cached model answer either
        lstrace.note(skipped="models switched off")
        return None
    key = hashlib.sha256((system + "\n" + user).encode()).hexdigest()[:24]
    if key in _cache:
        lstrace.note(cache="hit")
        return _cache[key]
    text, _pid = providers.run("llm", {"system": system, "user": user, "max_tokens": max_tokens}, cloud_only=cloud_only)
    if text and text.strip():
        _cache[key] = text
        try:
            os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
            json.dump(_cache, open(CACHE_PATH, "w", encoding="utf-8"), ensure_ascii=False)
        except Exception:
            pass
        return text
    return None


def complete_json(system, user, max_tokens=900, cloud_only=False):
    text = complete(system, user, max_tokens, cloud_only=cloud_only)
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group())
    except json.JSONDecodeError:
        try:
            return json.loads(re.sub(r",\s*([}\]])", r"\1", m.group()))
        except Exception:
            return None
