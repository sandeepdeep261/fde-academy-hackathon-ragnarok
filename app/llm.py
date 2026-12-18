"""Free models behind one call, tried in order (LLM_CHAIN), with a disk cache of answers so that
repeated runs do not spend the small free quotas."""
import hashlib
import json
import os
import re
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(HERE, "cache", "llm.json")
_cache = {}
try:
    _cache = json.load(open(CACHE_PATH, encoding="utf-8"))
except Exception:
    pass
DEFAULT_CHAIN = ("https://api.groq.com/openai/v1|openai/gpt-oss-120b|GROQ_API_KEY,"
                 "https://api.groq.com/openai/v1|openai/gpt-oss-20b|GROQ_API_KEY,"
                 "https://api.groq.com/openai/v1|qwen/qwen3-32b|GROQ_API_KEY,"
                 "https://openrouter.ai/api/v1|openai/gpt-oss-20b:free|OPENROUTER_API_KEY,"
                 "https://generativelanguage.googleapis.com/v1beta/openai|gemini-2.5-flash|GEMINI_API_KEY")


def chain():
    return [m.split("|") for m in os.environ.get("LLM_CHAIN", DEFAULT_CHAIN).split(",") if m.count("|") == 2]


def available():
    return any(k == "NONE" or os.environ.get(k) for _, _, k in chain())


def complete(system, user, max_tokens=900):
    key = hashlib.sha256((system + "\n" + user).encode()).hexdigest()[:24]
    if key in _cache:
        return _cache[key]
    from openai import OpenAI
    for base, model, env in chain():
        api = os.environ.get(env, "") if env != "NONE" else "none"
        if not api:
            continue
        try:
            client = OpenAI(base_url=base, api_key=api, timeout=40, max_retries=0)
            out = client.chat.completions.create(model=model, temperature=0, max_tokens=max_tokens,
                                                 messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            text = out.choices[0].message.content or ""
            if text.strip():
                _cache[key] = text
                try:
                    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
                    json.dump(_cache, open(CACHE_PATH, "w", encoding="utf-8"), ensure_ascii=False)
                except Exception:
                    pass
                return text
        except Exception as e:
            print(f"llm {model}: {type(e).__name__}: {str(e)[:120]}")
            time.sleep(0.5)
    return None


def complete_json(system, user, max_tokens=900):
    text = complete(system, user, max_tokens)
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
