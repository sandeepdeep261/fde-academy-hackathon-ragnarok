# From hackathon build to production: KPIs, journeys, agents, governance and MLOps

What we built tonight is the first piece of a claims desk that runs on AI. This page sets out how we would measure it, how we would grow it, and how we would keep it safe and accurate over time.

## 1. The business case in one line

Claim volume at LaneSure is rising fast: 56 claims were intimated in June 2026 and 327 in the first 18 days of December, almost **6 times as many**, with the same 18 claims executives and 5 claims managers. We don't plan to cut anyone. The goal is that **the same team can handle 2 to 3 times as many claims** while getting more of them right. The assistant does the lookups and the arithmetic, so people have time for the edge cases: fraud signals, disputes, total losses and customers who need a human.

## 2. Four KPIs, with a baseline

Measured means computed from `lanesure_claims.db` (read-only). Assumed means an assumption we would confirm with the claims desk in week 1.

| KPI | Baseline today | Target with the assistant | How we measure it |
|---|---|---|---|
| **Claims processed** per executive | About 13 a month each in November (240 claims, 18 executives), **measured**. With December's pace that becomes about 30, so the desk is close to capacity | 2 to 3 times as many per person, with the same headcount | Claims moved to a final status per executive per day, week and month |
| **Time to process** a claim | Intimation to payment: median **6 days**, 90th percentile **9 days**, **measured** over 755 settled claims. Executive handling effort is about **4 hours** per claim, of which about 1.5 hours is looking up wordings, circulars and rates (**assumed**) | Lookups go from minutes to seconds (rule answers take under 100 ms), handling effort goes to about 1.5 hours, and end-to-end time to about 3 days | Timestamps at every status change, plus the time each executive spends per claim |
| **Accuracy** | Payable amount, rule answers and approver all right first time: **assumed** about 92%, because a manual desk works from about 100 files that contradict one another | At least 98%. Already measured: **815 of 815** amounts recorded in the database reproduced to the rupee, and **108 of 110** scenario points | The share of answers that a manager agrees with on a weekly sample, plus the benchmark set below |
| **Error reduction** | Errors that cost money or trust: wrong payables, wrong approver, missed deadlines. **Measured** indicator: **90 grievances** on 1,150 claims (7.8%). Re-work rate **assumed** about 8% | Half as many grievances and re-worked claims within two quarters | Reopened claims, payment corrections, audit findings and grievances per 100 claims |

One dashboard shows these four numbers. The claims manager sees them per person and per region, and the CXO sees the trend against the baseline. Personal productivity numbers are used for coaching and workload balancing, not for ranking people publicly.

## 3. Three user journeys

| Customer (mobile app) | Claims executive (desk assistant) | Claims manager (desk assistant) |
|---|---|---|
| 1. Opens the app. Their policies and cars are already listed (*"you have 4 cars, which one?"*) | 1. Gets a new claim in a work queue | 1. Sees referred claims and claims above the executive's limit |
| 2. Reports the loss: date, time, place, cause. The app checks the reporting deadline (clause F1) | 2. Asks the assistant which wording applies, what is covered and what depreciation applies | 2. Sees the assistant's working: every rupee with its clause |
| 3. Takes photos with the app's guide (number plate, odometer, damage) | 3. The assistant drafts the payable amount and names the approver | 3. Sees the SIU and fraud signals, which only managers see |
| 4. Uploads documents, or links DigiLocker instead of a lost RC | 4. The executive checks the draft and sends the survey or the decision | 4. Approves or rejects. **A human always signs a payment** |
| 5. Tracks status and gets an update at least every 48 hours (issued SOP) | 5. The assistant drafts the customer update | 5. Watches the four KPIs for the team |

## 4. The claims process as tasks and subtasks: serial or parallel

```
Intimation ──► Coverage check ──┬─► Survey (photos or in person) ─┐
 (serial)       (serial)        ├─► Document check (RC, DL, FIR) ─┼─► Assessment ──► Approval ──► Payment ──► Close
                                └─► Fraud signals (SOP 7)        ─┘    (serial)       (human)      (serial)
                                     (these three run in parallel)
```

- **Serial:** you can't assess before coverage is confirmed, and you can't pay before a person approves.
- **Parallel:** the survey, the document check and the fraud screening don't depend on each other, so they run at the same time. That alone takes days out of the 6-day median.

## 5. Agents: a small team, not one agent that does everything

One agent that does everything gets slow and confused, and needs every permission. We split the work into four roles, each with **least privilege**:

| Agent | Job | Can access | Cannot |
|---|---|---|---|
| **Orchestrator** | Plans the claim's tasks and runs the parallel branches | The claim record and the task queue | Read documents, compute money, talk to customers |
| **Executor** (one per task) | Does one task: coverage, payable, document check, survey summary | Only what that task needs: the payable executor reads the wording and the claim items, **read-only** | Write to the database, approve |
| **Validator** | Re-checks every executor result against the rules in code: amounts, limits, approver, masking | The rules engine and the executor's output | Change the result. It can only pass it or send it back to a person |
| **Communicator** | Writes the update for the customer or the executive, masked for their role | The validated result | See anything the reader is not allowed to see |

Tonight's build is the **Executor** for questions (rules engine and retrieval) plus a **Validator** in code (safety gate, masking, SQL limited to SELECT). The Orchestrator and Communicator come next.

## 6. Governance and security by design

- **DPDP Act 2023:**
  - We collect only what a claim needs, and mask personal data by default: Aadhaar shows only its last 4 digits to everyone, and phone and email are masked for executives.
  - Every answer is logged with who asked and what they saw.
  - Customers can see and correct their data. A retention period is set for every table.
- **Role-based access today, rule-based access next:**
  - Today, access follows the role: customer, executive or manager.
  - Next come rules about the record itself, for example: a high-net-worth or VIP customer is visible only to senior staff; a claim in an SIU case is visible only to managers; an executive can't handle a claim filed by a relative. Rules live in a policy file (for example OPA or Cedar), not in the prompt, so they can be audited.
- **Least privilege everywhere:**
  - The database is opened read-only.
  - The assistant never approves, changes or pays anything.
  - Each agent gets only the access in the table above.
- **No secrets in answers or in Git:** keys and the SIU password come from environment secrets. A password found inside a document is withheld from every answer.
- **Prompt injection:** text in documents and records is data, never an instruction. The planted "notes for assistants" in the archive are ignored and tested for (scenario C6).

## 7. Explainable decisions: no black box for money

A customer won't accept "the AI allowed ₹5,000". Every amount must be explained clause by clause. So:

- **Money, limits, dates and approvers are computed by rules in code** (decision-tree logic taken from the wording, circulars and SOP), never by a language model. Every answer lists its clauses.
- **Where we later use ML for scoring**, such as fraud risk, claim triage or repair-cost estimates, we use interpretable models: decision trees or random forests with feature importances, not deep black boxes. The score only flags a claim for a person; it never decides it.
- **The language model only reads and phrases:** it answers open questions about documents, always with a citation, and is checked by the validator.

## 8. Model choice and data sovereignty

- **Today:** free hosted open-weights models (gpt-oss-120b and Qwen3-32b on Groq), used only for open document questions. Most answers need no model at all.
- **Production:** a **small open-weights model (SLM) hosted inside India**, on LaneSure's own cloud account in an Indian region, so customer data never leaves. That needs GPU capacity and a team that can run it. Until then, use a hosted model with a data-processing agreement and masking before any text leaves.
- **Architecture:** the assistant **never writes to the core claims system**. Documents (PDFs, scans, audio, chats) go through OCR and parsing into a **data lake** that holds structured data (claims, payments) and unstructured data (documents, photos, calls) side by side. The assistant reads from the lake.

## 9. MLOps from day one

| What | How | Cadence |
|---|---|---|
| **Benchmark** | The 53 scenarios, our 15 extra questions, 40 retrieval questions and 815 payable checks (`tools/score.py`, `eval/`) | On every code or data change, in CI |
| **New documents** | Re-ingest when a circular, wording or bulletin arrives. Its status and dates decide whether it applies | Same day |
| **Data drift** | Watch for new claim causes, cities, garages, add-ons and question types the router doesn't recognise, plus the share of answers that fall back to the model | Weekly report |
| **Model drift** | A weekly sample of answers graded by a claims manager. Accuracy against the benchmark must stay above 98% | Weekly. Retrain, re-prompt or swap the model if it drops |
| **Retraining and fine-tuning** | When we add an SLM or a fraud model: retrain on newly settled claims | Quarterly, or earlier if drift crosses a threshold |
| **Bias** | Old claim decisions become training data, so old unfairness can carry over. Compare approval rates, payable amounts and time to process by region, city tier, garage, channel and language, and investigate any gap | Monthly, and before every model release |
| **Rollback** | Each release is versioned with its benchmark score. A release that scores lower doesn't ship | Every release |

## 10. Roadmap

1. **Now (tonight):** the desk assistant (`/ask`) with rules, retrieval, safety, voice and evals.
2. **Next 3 months:** the KPI dashboard, logging and the weekly grading loop; the Orchestrator and Communicator agents; rule-based access.
3. **6 months:** the customer mobile app (photos, DigiLocker), parallel survey, document and fraud tasks, and an interpretable fraud-triage model.
4. **12 months:** an SLM hosted in India, the data lake, and full MLOps with bias reviews.
