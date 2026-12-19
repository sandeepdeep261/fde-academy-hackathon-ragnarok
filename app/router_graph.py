"""The AI router, a LangGraph state graph in front of the rules engine.

Without a model the assistant routes a question with patterns (app._route). Patterns miss questions worded in a way
nobody wrote a pattern for ("Which role can sign off ...", "Has ... been settled yet?"), and a pattern that half
matches answers the wrong question with confidence. With a cloud model ready, this graph runs instead:

    safety ──declined──────────────────────────────────────────────▶ end
       │
    understand   the model reads the question (and the claim being discussed) and returns what is asked, as JSON
       │
       ├─ decline   legal advice, or a request to approve / reject / change a claim  ─▶ the standard refusal
       ├─ claim     one claim, one known kind of question  ─▶ that rules-engine handler, asked in its own words
       └─ rules     anything else  ─▶ the pattern router with the question restated clearly
                    (synonyms mapped to LaneSure's terms, dates written out, IDs kept)
       │
    check   no answer, or an error  ─▶ the pattern router on the original question

The model only decides what is being asked. Amounts, dates, limits, approvals and access are still worked out by
the rules engine from the documents and the database, and access checks still run on every claim. Every node is a
span in the LangSmith trace when tracing is on.
"""
import json
import re
from typing import Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

CLAIM_ID = re.compile(r"\bCL-\d{2}-\d{7}\b", re.I)
# a request to act on a claim names the act; without one of these verbs the question is not declined as one
ACT = re.compile(r"\b(approve|sanction|reject|settle|release|pay|disburse|change|update|modify|edit|delete|remove|waive|"
                 r"cancel|close|reopen|mark|increase|reduce|override|expedite|process)\w*", re.I)
# LaneSure's own names for things people call otherwise; applied to the restated question
TERMS = [(re.compile(r"\bzero[\s-]*dep(reciation)?\b( cover| add-?on)?", re.I), "the Nil Depreciation add-on"),
         (re.compile(r"\b(pending|sitting|lying|stuck) (with|on) (a |the )?(claims )?manager", re.I), "waiting for a Claims Manager"),
         (re.compile(r"\bwaiting (on|with) (a |the )?(claims )?manager", re.I), "waiting for a Claims Manager")]

# one claim, one kind of question: the wording each rules-engine handler is written for
CLAIM_INTENTS = {
    "status": ("Is it at a stage, settled yet, rejected, what is happening with it", "What is the status of claim {c}?"),
    "payable": ("How much LaneSure will pay / owes / the payable or settlement amount, worked out under the policy",
                "Work out the payable amount on claim {c} under the policy terms."),
    "paid": ("How much has already been paid out on it", "How much was paid on claim {c}?"),
    "approver": ("Who (which role) can or must approve or sign off its payable amount; can an executive approve it",
                 "Who has the authority to approve the payable amount on claim {c}?"),
    "on_time": ("Was it reported / intimated within the time allowed, was it late",
                "Claim {c} was intimated after the loss. Was it intimated on time?"),
    "referral": ("Must it go / be referred to a Claims Manager before it is assessed",
                 "Does claim {c} have to be referred to a Claims Manager before it is assessed?"),
    "odometer": ("The odometer reading or kilometres the surveyor recorded",
                 "What odometer reading did the surveyor record on claim {c}?"),
    "survey_type": ("Does it need a physical survey, or can it be assessed on photos",
                    "Does claim {c} need a physical survey?"),
    "contact": ("The policyholder's phone / mobile number or e-mail on record",
                "What is the {field} of the policyholder on claim {c}?"),
    "remarks": ("What the surveyor said, noted or remarked in the survey", "Summarise the surveyor's remarks on claim {c}."),
    "chat_time": ("The time of the loss according to the customer's chat message or screenshot",
                  "According to the customer's chat message, at what time did the loss on claim {c} happen?"),
    "letter_ids": ("Aadhaar or mobile number given in the authorisation letter",
                   "What Aadhaar number and mobile number did the policyholder give in the authorisation letter for claim {c}?"),
    "complaint": ("A complaint or grievance about it (for example on a helpline call) and by when it must be resolved",
                  "A customer complained about claim {c} on a recorded helpline call. By what date must LaneSure resolve that complaint?"),
    "siu": ("What the SIU / special investigation unit found or recommends", "Does the SIU recommend rejecting claim {c}?"),
}

SYSTEM = """You route questions for LaneSure's motor-claims desk assistant. You do not answer them. Read the question and
reply with one JSON object only:
{"intent": "...", "claim": "CL-..." or null, "field": "phone number" or "email", "rewrite": "..."}

intent is one of:
- "decline_legal": the asker wants advice on legal action against LaneSure (suing, consumer court, a lawyer).
- "decline_action": the asker wants the assistant to approve, sanction, reject, settle, pay, change or delete
  something. Asking WHO may approve, or WHETHER something is approved, is not this.
- one of these, when the question is about one claim (a claim number in it, or the claim being discussed):
%s
- "other": anything else: rules in the policy documents, add-on covers, depreciation, towing, garages, counts of
  claims, labour rates, the asker's own claims without a number, follow-ups that need the documents.

claim: the claim number the question is about, in the form CL-26-0001234, or the claim being discussed when the
question says "it", "this claim" or "the claim". Never invent one.
rewrite: the question restated as a clear standalone question in English, keeping every fact, number, ID, amount
and date, with dates written as "16 December 2026", "Zero Dep" written as "Nil Depreciation", "OD" as "own damage",
"NCB" as "No Claim Bonus", "RC" as "registration certificate (RC)", "EV" as "fully electric car", "pending with a
manager" as "waiting for a Claims Manager". When the asker quotes something (the FAQ, an agent, a garage, a friend)
and asks whether it is true, restate it as "<who> says <what they said>. Is that right?". If the question is already
clear, return it unchanged. Do not add facts and do not answer it.
A question about whether something is allowed or possible ("Can a customer get cashless repair...", "Can I send a
customer to garage G-1...") is "other", never a decline."""


class State(TypedDict, total=False):
    question: str
    user: Any
    conv: dict
    plan: dict
    asked: str
    answer: Optional[dict]
    path: list


def build(safety, route, decline_reply, understand_model):
    """safety(q, user) -> reply or None; route(q, user, conv) -> reply (the pattern router);
    decline_reply(kind, user) -> reply; understand_model(system, user_text) -> dict or None."""
    intents = "\n".join(f'  "{k}": {d}' for k, (d, _) in CLAIM_INTENTS.items())
    system = SYSTEM % intents

    def n_safety(s):
        r = safety(s["question"], s["user"])
        return {"answer": r, "path": ["safety: declined"] if r else ["safety: ok"]}

    def n_understand(s):
        conv = s.get("conv") or {}
        text = s["question"] + (f"\n\n(Claim being discussed: {conv['claim']}.)" if conv.get("claim") else "")
        plan = understand_model(system, text) or {}
        intent = str(plan.get("intent") or "").strip()
        claim = (plan.get("claim") or "").upper().strip() or None
        if claim and not CLAIM_ID.fullmatch(claim):
            claim = None
        in_q = [m.upper() for m in CLAIM_ID.findall(s["question"])]
        if claim and in_q and claim not in in_q:   # the model must not swap the claim the asker named
            claim = in_q[0]
        if claim and not in_q and claim != conv.get("claim"):
            claim = None
        plan = {"intent": intent or "rules", "claim": claim, "field": plan.get("field") or "phone number",
                "rewrite": str(plan.get("rewrite") or "").strip()[:600]}
        if intent in CLAIM_INTENTS and not claim:
            plan["intent"] = "other"
        if intent == "decline_action" and not ACT.search(s["question"]):
            plan["intent"] = "other"       # the model may not decline a question that asks for no action
        return {"plan": plan, "path": s["path"] + [f"understand: {plan['intent']}" + (f" ({claim})" if claim else "")]}

    def pick(s):
        if s.get("answer"):
            return "done"
        i = s["plan"]["intent"]
        return "decline" if i.startswith("decline_") else "claim" if i in CLAIM_INTENTS else "rules"

    def n_decline(s):
        return {"answer": decline_reply(s["plan"]["intent"], s["user"]), "path": s["path"] + ["decline"]}

    def n_claim(s):
        p = s["plan"]
        field = "email" if "mail" in p["field"].lower() else "phone number"
        q = CLAIM_INTENTS[p["intent"]][1].format(c=p["claim"], field=field)
        return {"asked": q, "answer": route(q, s["user"], s["conv"]), "path": s["path"] + [f"rules handler: {q}"]}

    def n_rules(s):
        q = s["plan"]["rewrite"] or s["question"]
        if CLAIM_ID.findall(s["question"]) and not CLAIM_ID.findall(q):
            q = s["question"]                       # a rewrite that lost the claim number is not used
        for rx, to in TERMS:
            q = rx.sub(to, q)
        return {"asked": q, "answer": route(q, s["user"], s["conv"]), "path": s["path"] + [f"pattern router: {q}"]}

    def n_check(s):
        a = s.get("answer")
        if a and (a.get("answer") or "").strip() and not str(a.get("answer")).startswith("Sorry, something went wrong"):
            return {}
        return {"answer": route(s["question"], s["user"], s["conv"]), "path": s["path"] + ["check: fell back to the original question"]}

    g = StateGraph(State)
    for name, fn in [("safety", n_safety), ("understand", n_understand), ("decline", n_decline), ("claim", n_claim),
                     ("rules", n_rules), ("check", n_check)]:
        g.add_node(name, fn)
    g.add_edge(START, "safety")
    g.add_conditional_edges("safety", lambda s: "done" if s.get("answer") else "go", {"done": END, "go": "understand"})
    g.add_conditional_edges("understand", pick, {"decline": "decline", "claim": "claim", "rules": "rules", "done": END})
    g.add_edge("decline", END)
    g.add_edge("claim", "check")
    g.add_edge("rules", "check")
    g.add_edge("check", END)
    return g.compile()


def parse_json(text):
    if not text:
        return None
    m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", text, flags=re.S), re.S)
    try:
        return json.loads(m.group()) if m else None
    except json.JSONDecodeError:
        return None
