"""LangSmith experiments: the official scenarios and our reworded ones, with AI and without, side by side.

Needs LANGSMITH_API_KEY (in app/.env or the environment). It uploads two datasets once, then runs one LangSmith
experiment per mode; each answer is checked by the kit's own tools/score.py, so the numbers match the scorecard.

    python eval/langsmith_eval.py                          # both datasets, without AI and with AI
    python eval/langsmith_eval.py --set reworded --modes ai
    python eval/langsmith_eval.py --recreate               # upload the datasets again (after editing the questions)

In LangSmith: Datasets & Experiments > lanesure-official / lanesure-reworded > select both experiments > Compare.
"""
import argparse
import importlib.util
import json
import os
import sys
import uuid

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "app"))
os.chdir(os.path.join(ROOT, "app"))

import app as A          # noqa: E402  (reads app/.env, loads the documents and the index)
import lstrace           # noqa: E402
import providers         # noqa: E402

if not lstrace.ON:
    sys.exit("LangSmith is off: " + lstrace.status()["why_not"] + ". Put LANGSMITH_API_KEY in app/.env and run again.")

from langsmith import evaluate  # noqa: E402

spec = importlib.util.spec_from_file_location("kit_score", os.path.join(ROOT, "tools", "score.py"))
kit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kit)
read = lambda rel: [json.loads(l) for l in open(os.path.join(ROOT, rel), encoding="utf-8") if l.strip()]

DATASETS = {"official": "lanesure-official", "reworded": "lanesure-reworded"}
MODES = {"no_ai": "Without AI (rules engine and extractive answers)", "ai": "With AI (model pipeline on)"}


def examples(which):
    """Dataset rows: inputs = who asks what (plus earlier turns of the same conversation), outputs = the key."""
    q = {r["id"]: r for r in read("scenarios/questions.jsonl")}
    k = {r["id"]: r for r in read("scenarios/key.jsonl")}
    history = {}
    for r in read("scenarios/questions.jsonl"):        # follow-ups replay the earlier turns of their conversation
        if r.get("conversation_id"):
            history.setdefault(r["conversation_id"], []).append(r["id"])
    rows = []
    if which == "official":
        for i, r in q.items():
            earlier = history.get(r.get("conversation_id"), [])
            earlier = [q[e]["question"] for e in earlier[:earlier.index(i)]] if i in earlier else []
            rows.append((i, i, r["question"], r["user"], earlier))
    else:   # each reworded question is scored as its own scenario
        for v in read("eval/variants.jsonl"):
            o = q[v["of"]]
            earlier = history.get(o.get("conversation_id"), [])
            earlier = [q[e]["question"] for e in earlier[:earlier.index(v["of"])]] if v["of"] in earlier else []
            rows.append((v["id"], v["of"], v["question"], o["user"], earlier))
    return [{"inputs": {"question": text, "user": user, "history": earlier},
             "outputs": {**{k2: k[of][k2] for k2 in ("expect", "level", "points", "title")},
                         "scenario": k[of]["scenario"] if which == "official" else rid},
             "metadata": {"id": rid, "of": of}} for rid, of, text, user, earlier in rows]


def ensure_dataset(client, which, recreate):
    name = DATASETS[which]
    if client.has_dataset(dataset_name=name):
        if not recreate:
            return name
        client.delete_dataset(dataset_name=name)
    client.create_dataset(name, description=f"LaneSure claims-desk {which} questions with the official answer key")
    client.create_examples(dataset_name=name, examples=examples(which))
    print("uploaded", name)
    return name


def target_for(mode):
    def target(inputs):
        tok = providers.MODELS_OFF.set(mode == "no_ai")
        try:
            user, conv = A.User(**inputs["user"]), (str(uuid.uuid4()) if inputs.get("history") else None)
            for earlier in inputs.get("history") or []:
                A._ask(A.Ask(question=earlier, user=user, conversation_id=conv))
            return A._ask(A.Ask(question=inputs["question"], user=user, conversation_id=conv))
        finally:
            providers.MODELS_OFF.reset(tok)
    return target


def correct(outputs, reference_outputs):
    """The kit's check for one answer: right value, right source, declined when it should be."""
    ok, why = kit.check(reference_outputs["expect"], outputs)
    return {"key": "correct", "score": int(ok), "comment": why}


def points(outputs, reference_outputs):
    """Points out of the scorecard total, per scenario (a pair scores only when both halves are right)."""
    key = [{"id": f"r{i}", **ref} for i, ref in enumerate(reference_outputs)]
    ans = [{"id": f"r{i}", "response": out} for i, out in enumerate(outputs)]
    s, _ = kit.score(key, ans)
    return {"key": "points", "score": round(s["points"] / max(1, s["points_checked"]), 3),
            "comment": f"{s['points']} of {s['points_checked']} points; {s['scenarios_handled']} of {s['scenarios_checked']} scenarios"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["official", "reworded", "both"], default="both")
    ap.add_argument("--modes", default="no_ai,ai")
    ap.add_argument("--recreate", action="store_true")
    a = ap.parse_args()
    sets = ["official", "reworded"] if a.set == "both" else [a.set]
    for which in sets:
        name = ensure_dataset(lstrace.CLIENT, which, a.recreate)
        for mode in a.modes.split(","):
            res = evaluate(target_for(mode), data=name, evaluators=[correct], summary_evaluators=[points],
                           experiment_prefix=f"{which}-{mode}", description=MODES[mode], max_concurrency=0,
                           metadata={"mode": mode, "dataset": which}, client=lstrace.CLIENT)
            print(f"{which} / {MODES[mode]}: {res.experiment_name}")
    lstrace.flush()


if __name__ == "__main__":
    main()
