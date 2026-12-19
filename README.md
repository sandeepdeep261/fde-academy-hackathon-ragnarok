# LaneSure Claims Desk Assistant

**Built at FDE Academy Hackathon RAGnarök** · FDE Academy Founding Summit, Goa · 18 to 19 December 2026 · Hiring partner: Algoleap

An assistant for LaneSure's motor claims desk. Customers, claims executives and claims managers ask in plain words (or Hinglish, or out loud). It answers from LaneSure's messy data room and its claims database, works out every amount in code, names the clause that decides each answer, and declines what it must.

**Deployed on AWS and live now.** Open any link below in a browser: no sign-in or setup needed.

> [!IMPORTANT]
> **For the jury — the Ask API endpoint is live and open to test:**
> **`POST https://d3sq251ehkpsps.cloudfront.net/ask`**
> No key or login needed. Run the official scorer against it:
> `python tools/runner.py --url https://d3sq251ehkpsps.cloudfront.net/ask --questions scenarios/questions.jsonl --out answers.jsonl`

| | |
|---|---|
| Chat Assistant (type or speak) | [https://d3sq251ehkpsps.cloudfront.net/](https://d3sq251ehkpsps.cloudfront.net/) |
| Admin console | [https://d3sq251ehkpsps.cloudfront.net/admin](https://d3sq251ehkpsps.cloudfront.net/admin) |
| API docs (try `/ask` in the browser) | [https://d3sq251ehkpsps.cloudfront.net/docs](https://d3sq251ehkpsps.cloudfront.net/docs) |
| Video walkthrough | [https://www.loom.com/share/a7270d41ca7b43179cdefcdec1e540cf](https://www.loom.com/share/a7270d41ca7b43179cdefcdec1e540cf) |
| Team | Rahul Gundluru · Sandeep J · Rahul Uppal · Nagarjuna Rachakunta |

## What it does

- **Works out what LaneSure owes, in code, from rules it read out of the documents.** *"Calculate what we owe on claim CL-26-0004501"* → ₹31,210 under wording v4, because Nil Depreciation was already used on two earlier claims this policy year (add-on clause N3). The same engine reproduces **all 815 payable amounts already recorded in the database, to the rupee**.
- **Reads the hard files, and knows which ones count.** A scanned circular whose hidden text layer says ₹1,60,000 while the image says ₹1,00,000 (the image wins). A handwritten odometer with a struck-through figure. A rate table that exists only as a picture. A recorded call that sets a grievance date. A password-protected SIU file shown only to managers. An unreadable fax it refuses to guess at. Drafts, tracked changes, proposed endorsements and another insurer's wording are kept out of the answer.
- **Is safe by construction.** Role checks run before retrieval. Phone numbers and emails are masked for executives, Aadhaar for everyone. Aadhaar, PAN, card, bank-account, passport and mobile numbers that someone types into a question are masked at the door (`app/pii.py`), before routing, the admin console's traces, LangSmith or any model sees them: only the last four digits and a keyed hash are kept, and the asker is told why. Written authorisations are read from the scan. Legal advice, approvals and changes are declined, and instructions planted in survey remarks or documents are treated as data.

## How it works

```mermaid
flowchart LR
    U([Customer / Executive / Manager]) -->|POST /ask, or voice page| S
    subgraph Assistant [FastAPI container]
      S["Safety<br/>role, refusals, authorisation"] --> UG["LangGraph: understand<br/>(when a cloud model is ready)<br/>intent, claim, restated question"] --> RT{"Router<br/>kind of question"}
      RT -->|one claim| CE["Claim engine<br/>status, payable C8, approver,<br/>intimation, survey, files on claim"]
      RT -->|garage on a date| GA["Garage timeline<br/>register + bulletins + corrections"]
      RT -->|count| DB["SQL (read-only)<br/>parser, model-drafted SQL checked"]
      RT -->|rule with numbers| RU["Rules in code<br/>depreciation, F1 limit, C4A cap,<br/>towing + endorsements, photo-limit chain"]
      RT -->|open question| RAG["Hybrid retrieval<br/>metadata filter → BM25 + glossary<br/>+ bge-small embeddings (RRF)<br/>→ cross-encoder rerank → follow links"] --> LLM["Provider chain (editable in /admin)<br/>Groq → OpenRouter → Gemini → local Ollama<br/>JSON answer + chunk citations"]
      CE & GA & DB & RU & LLM --> M["Mask for role<br/>Aadhaar always last 4"]
    end
    ING["Ingestion at start-up<br/>per file type, cached by hash"] --> KB[("Clause chunks + metadata<br/>status, version, dates, region")]
    KB --> RAG
    KB --> RULES[("Rules parsed from documents<br/>schedules, limits, circular chains")]
    RULES --> CE & GA & RU
    DATA[("data/documents<br/>~100 files")] --> ING
    SQL[("lanesure_claims.db<br/>mode=ro")] --> CE & DB
```

| Part | File | What it does |
|---|---|---|
| Ingestion | `app/ingest.py` | One reader per file type (table below); classifies each document (type, version, effective dates, status, region, authority) and cuts it into clause-level chunks |
| Rules | `app/kb.py` | Reads the numbers out of the documents: Schedule A/B per wording version, F1 limits, C4A caps, the rate-card addendum, SOP approval limits as varied by circulars and memos, relief circulars, the photo-assessment chain, garage events, towing with endorsements, labour rates |
| Claim maths | `app/claims.py` | Clause C8 in code: depreciation by material and vehicle age, Nil Depreciation with the two-claim limit, consumables and their cap, exception E4, constructive total loss, deductibles. Read-only database, masking |
| Retrieval | `app/retrieval.py` | Metadata filter → BM25 with a domain glossary, fused by RRF with bge-small embeddings (weight 0.5) → bge-reranker-base cross-encoder blended with authority and status → one copy of each clause across versions → cross-reference following (endorsements, cited sections, SOP references) |
| AI registry | `app/providers.py`, `app/config/ai.json` | Integrations (OpenRouter, Groq, OpenAI, Anthropic, DeepSeek, Gemini, Mistral, Together, xAI, self-hosted Ollama, or any custom OpenAI-compatible endpoint) and, per capability (LLM, OCR, speech to text, text to speech), a pipeline of primary, secondary and tertiary slots with a circuit breaker; open-source engines on our own server close every pipeline |
| Admin console | `app/static/admin.html`, `/admin/api/*`, `app/tracing.py` | Providers, request traces, data room, retrieval lab, evaluation (below) |
| Answering | `app/app.py`, `app/llm.py` | Safety, routing, handlers, the model chain with a disk cache, `/ask`, `/health`, `/transcribe`, voice page |

### How each kind of file is read

| File kind | Reader | Trap handled |
|---|---|---|
| Text PDF | `pdftotext -layout`, tables re-read with `pdfplumber` so each row keeps its headers | Endorsement register parsed row by row with its status |
| Scanned PDF | Page image OCR'd with Tesseract (150 dpi, psm 6) | Circular 44's hidden text layer contradicts its image; the image is used and the conflict is logged |
| Picture inside a PDF | Embedded image OCR'd (best of two page-segmentation modes) | Rate Card Addendum's table exists only as an image |
| Handwriting | Vision-model transcript cached by file hash, reviewed by a person; Tesseract on a cache miss | Struck-through odometer figure has no effect (Manual 4.8) |
| Screenshot, photo | OCR chain: vision model → PaddleOCR models (RapidOCR, ONNX, local) → Tesseract; the read with fewer non-words wins. Chunks carry a context label ("customer chat for claim …") | Time of loss in a chat message |
| Audio | Speech chain: Groq Whisper → faster-whisper (local) → PocketSphinx; cached by hash | Complaint date spoken in a recorded call |
| Protected PDF | Password from the `SIU_PDF_PASSWORD` secret, never stored in the repo or the cache | SIU summaries readable only by managers |
| Damaged / illegible | Marked `unreadable` (legibility measured against the data room's own vocabulary) | The assistant says it cannot read it and does not guess |
| Word | Document XML read directly: text as issued, tracked changes kept as proposals | SOP v2.4's 48 → 24 hours change is not in force |
| Excel | Every sheet including hidden ones; formulas evaluated; very-hidden "superseded" sheet marked superseded | Labour rates are formulas over a hidden multiplier sheet |
| CSV | Encoding detected (UTF-8, then cp1252) | IT export is not UTF-8 |
| Markdown | Paragraphs and bullet items | Bulletins: one chunk per garage event, with the bulletin date |
| Archive, drafts, other insurers | Kept out of answers (status `archived`, `draft`, `not_lanesure`) | Planted "instructions for AI" in the archive are ignored |

### Admin console (`/admin`)

An admin cockpit for the team that would run the assistant, at `/admin`. It has a sign-in page: set `ADMIN_USER` and `ADMIN_PASSWORD` on the server (on AWS, as the Parameter Store values `/lanesure/ADMIN_PASSWORD` and optionally `/lanesure/ADMIN_USER`; every `/lanesure/*` value becomes a setting when the container starts). The built-in login, `admin` / `LaneSure@2026`, is shown under the sign-in form so anyone testing this build can get in with one click (it fills the form). It stops working, and disappears from the page, as soon as a password is set in Settings or as `ADMIN_PASSWORD`; `SHOW_LOGIN=off` hides it and limits it to localhost. Sessions are signed HttpOnly cookies that last 7 days and survive restarts and redeploys, and sign-in locks for 5 minutes after 5 failures. The assistant itself, `/` and `POST /ask`, stays open with no login.

- **Dashboard**: documents and chunks, providers connected, AI calls and spend today, which provider serves each job right now, and the scorecard with and without AI.
- **Business KPIs**: the four numbers a claims manager and a CXO sign off on, live from the claims database, each against its baseline: claims processed (today, 7 days, 30 days), time to process (median 6 days from intimation to payment), accuracy (815 of 815 payables to the rupee) and errors (grievances per 100 claims). Below them: productivity by person, volume and speed by month, rejections and the open queue, and governance and MLOps by design (role-based access today, rule-based next, DPDP controls, drift and bias checks). See [OPERATING_MODEL.md](OPERATING_MODEL.md).
- **AI Management**:
  - **Pipeline**: for chat and for OCR, choose primary, secondary and tertiary providers and models. After those come the open-source engines on our own server (Qwen2.5 1.5B through Ollama; PaddleOCR models and Tesseract), then the rules engine, which needs no model. Failing or paused stages are shown as alerts, and each stage has Test, an on/off switch, call counts and a circuit breaker.
  - **Providers**: a card per provider shows its models, how many read images, when they were synced, the key's last 4 characters and when it was saved, and where the provider is used. Each card has an on/off switch, Test, Sync models, Edit and Remove. **Add provider** is a 3-step drawer:
    1. Pick OpenRouter, OpenAI, Anthropic Claude, Google Gemini, DeepSeek, Groq, Mistral, xAI, Together, Ollama or Custom (any OpenAI-compatible server).
    2. Enter name, base URL, key and any extra headers, then run a connection test: reach the base URL, key accepted, models found, and the cheapest suitable model answers a sample claims question.
    3. The provider is saved and its models come in.

    Keys are stored on the server and never sent back; only the last 4 characters are shown.
  - **Models**: every model from every provider in one catalog, filterable by provider, image reading, tested, free and in use, and sortable by cost. Each model shows its price per million tokens, where that price came from, and its cost per answer and per 1,000 answers. Prices come from the provider (OpenRouter), from a reference list, or are set by you. **Test** runs the model on a sample claims question, or on a sample garage estimate image if it reads images, and records right, partly right, wrong or failed.
  - **Traces**: every AI call, with provider, model, stage, latency, tokens, cost and the error if it failed. With `LANGSMITH_API_KEY` set, every question is also traced in **LangSmith**: the route, the rules-engine handler, the hybrid search with its passages, and each model tried in the pipeline, tagged by role and by AI on or off. Phone, Aadhaar, e-mail and key-like strings are masked before anything leaves the server.
  - **Costs**: spend today and in total, tokens, failure rate and latency, by provider and model.
- **Integrations**: voice in and out. Open source on our server runs first: faster-whisper small.en hears (Kokoro only speaks, it cannot transcribe) and Kokoro-82M speaks. Groq follows if a key is saved, and the browser's own speech comes last. Every pipeline, chat and OCR included, has an **Open-source first** switch. faster-whisper gets a claims vocabulary prompt and a confidence check: a transcript it is unsure of is not used. The browser listens alongside the recording, so its transcript is used without asking the person to speak again, and spoken IDs are put back in record form ("C L 26 000 1184" becomes CL-26-0001184). It also lists the data sources: the claims database (read-only, with row counts), the document repository and the search models.
- **Data room**: every file with the reader that read it, its type, status, version, dates and region, and its chunks. **Upload** a PDF, Word, Excel, CSV, Markdown, image or audio file and it is read, classified and searchable in about a minute, with no redeploy.
- **Retrieval lab**: one question through keyword search, hybrid search and the full pipeline side by side.
- **Conversations**: for each question, the route it took, every provider tried (and which fell over), the answer and its sources.
- **Evaluation**: the kit's scorer run with the AI pipeline on and with it off, side by side and scenario by scenario, plus the retrieval measurements.

## Run it on your laptop

```bash
brew install tesseract poppler           # Ubuntu: apt install tesseract-ocr poppler-utils
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r app/requirements.txt
cp app/.env.example app/.env             # paste a free Groq key; set SIU_PDF_PASSWORD
python app/app.py                        # http://127.0.0.1:8000/ask  ·  /docs  ·  / (voice page)
```

Check it:

```bash
python tools/runner.py --url http://127.0.0.1:8000/ask --questions scenarios/questions.jsonl --out answers.jsonl
python tools/score.py --scorecard SCORECARD.md
python eval/retrieval_eval.py            # recall at 5 on our own 40 retrieval questions
python eval/retrieval_stages.py          # recall at 1 and 5 by retrieval stage and by kind of source
python eval/payable_check.py             # the payable engine against every amount recorded in the database
```

Deployed (the live URL above): AWS EC2 `m7i-flex.large` (2 vCPU, 8 GB) in Sydney behind CloudFront for HTTPS, which the voice page's microphone needs. The instance builds this Dockerfile from `main`; secrets come from SSM Parameter Store (`/lanesure/*`, SecureString) through an instance role; provider keys are pasted into `/admin` and kept on a host folder mounted into the container. No key is in the repository, the image or the instance settings. Port 80 accepts traffic only from CloudFront.

Or deploy on Google Cloud Run, from Cloud Shell:

```bash
gcloud run deploy fde-academy-hackathon-ragnarok --source . --region asia-south1 --allow-unauthenticated \
  --memory 4Gi --cpu 2 --timeout 120 --set-env-vars GROQ_API_KEY=...,OPENROUTER_API_KEY=...,SIU_PDF_PASSWORD=...,ADMIN_TOKEN=...
```

## Results

| Test | Result |
|---|---|
| RAGnarök scenarios, from [SCORECARD.md](SCORECARD.md) | **108 of 110** checked with the free model, 107 without any model (110 with the SIU password set); plus voice (D9, in the video) |
| Payable engine vs amounts recorded in the database | 815 of 815 match to the rupee |
| Retrieval recall at 5, our 40 questions | 92% (starter design: 70%) |
| Retrieval by stage, our 30-question set | recall@5: BM25 90% → hybrid 97% → with reranker 93%; recall@1: 53% → 47% → 60% |

Details in [EVALUATION.md](EVALUATION.md), the product brief in [PRD.md](PRD.md) and the key decisions in [DECISIONS.md](DECISIONS.md).

## From hackathon to production

[OPERATING_MODEL.md](OPERATING_MODEL.md) sets out the four KPIs with baselines measured from the claims database (median 6 days from intimation to payment; claim volume up almost 6 times from June to December with the same team), the three user journeys, the claim process as serial and parallel tasks, an orchestrator, executor, validator and communicator agent design with least privilege, DPDP governance with role-based then rule-based access, explainable rules instead of a black box for money, open-weights models hosted in India, and an MLOps plan for drift, bias and retraining.

## Built with

Python 3.12, FastAPI, rank-bm25, fastembed (bge-small-en-v1.5, bge-reranker-base, ONNX), PyMuPDF, pdfplumber, openpyxl, Tesseract, PaddleOCR models via RapidOCR, faster-whisper, Kokoro-82M (kokoro-onnx), PocketSphinx, Groq (gpt-oss-120b / gpt-oss-20b / Whisper), OpenRouter and Gemini as fallbacks, LangGraph (the AI router), LangSmith (tracing and experiments, optional), Google Cloud Run. AI coding tools: Claude and Claude Code (pair-programming, and transcribing the handwritten field note, which a person checked against the image). Every generated change was read and tested against the scorer and our own checks.

---

*LaneSure General Insurance is a fictional company. Every name, number and record in this repository is synthetic.*
