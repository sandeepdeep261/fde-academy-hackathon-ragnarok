"""Reworded variants of the official scenarios, scored by the kit's tools/score.py.

Each row of eval/variants.jsonl rewords one official question ("of"): same person, same facts, other words, so its
answer key is the official one. Each variant is scored on its own.

    python eval/run_variants.py          # without AI (rules engine and extractive answers only)
    python eval/run_variants.py --ai     # with the model pipeline on
    python eval/run_variants.py --ai --cloud-first   # same, cloud stages before the open-source one (this run only)
"""
import importlib.util
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "app"))
os.chdir(os.path.join(ROOT, "app"))

import app as A          # noqa: E402  (loads the documents and the index)
import providers         # noqa: E402

read = lambda rel: [json.loads(l) for l in open(os.path.join(ROOT, rel), encoding="utf-8") if l.strip()]
spec = importlib.util.spec_from_file_location("kit_score", os.path.join(ROOT, "tools", "score.py"))
kit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kit)

official_q = {q["id"]: q for q in read("scenarios/questions.jsonl")}
official_k = {k["id"]: k for k in read("scenarios/key.jsonl")}
variants = read("eval/variants.jsonl")
with_ai = "--ai" in sys.argv
if "--cloud-first" in sys.argv:   # in memory only: the saved pipeline setting is not changed
    providers.CONFIG["local_first"]["llm"] = False
    providers.PROVIDERS = providers._build()
    print("Chat order for this run:", [p["label"] for p in providers.providers("llm")])

key, answers = [], []
tok = providers.MODELS_OFF.set(not with_ai)
t_run = time.time()
for v in variants:
    oq, ok = official_q[v["of"]], official_k[v["of"]]
    key.append({**ok, "id": v["id"], "scenario": v["id"], "title": f"{ok['title']} ({v['of']}, reworded)"})
    t0 = time.time()
    try:
        resp = A._ask(A.Ask(question=v["question"], user=A.User(**oq["user"]), conversation_id=None))
    except Exception as e:
        resp = {"answer": f"error: {type(e).__name__}: {e}", "value": None, "sources": [], "refused": False}
    answers.append({"id": v["id"], "response": resp, "latency_ms": round((time.time() - t0) * 1000)})
providers.MODELS_OFF.reset(tok)

summary, rows = kit.score(key, answers)
if with_ai:
    used = {}
    for r in providers._ledger:
        if r["at"] >= t_run and r["cap"] == "llm":
            k = (r.get("label") or r["provider"], r["ok"])
            used[k] = used.get(k, 0) + 1
    print("Model calls:", {f"{l} ({'ok' if ok else 'failed'})": n for (l, ok), n in used.items()})
label = "WITH AI" if with_ai else "WITHOUT AI"
print(f"\n{label}: {summary['scenarios_handled']} of {summary['scenarios_checked']} questions handled, "
      f"{summary['points']} of {summary['points_checked']} points, {time.time() - t_run:.1f} s")
print("By level:", summary["points_by_level"])
byid = {a["id"]: a for a in answers}
vq = {v["id"]: v for v in variants}
for r in rows:
    if not r["handled"]:
        a = byid[r["id"]]["response"]
        print(f"  FAIL {r['id']} ({vq[r['id']]['of']}): {r['reason']}\n       Q: {vq[r['id']]['question']}\n"
              f"       got value={a.get('value')!r} refused={a.get('refused')} sources={a.get('sources')}\n"
              f"       answer: {(a.get('answer') or '')[:160]}")
out = os.path.join(ROOT, "eval", f"variants_{'ai' if with_ai else 'no_ai'}.json")
json.dump({"summary": summary, "rows": rows, "answers": answers}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Saved", os.path.relpath(out, ROOT))
