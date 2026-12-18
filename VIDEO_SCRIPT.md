# Video script: 9 minutes 30 seconds (hard cap 10:00)

Record on the **live URL**, with the address bar visible. Zoom the browser to 125% and the editor to a large font. Never show `app/.env`. Practise once, then record in one take per part and join them.

---

## Part 1: How we built it (0:00 to 2:00)

**Show:** the GitHub commit history (`git log --oneline --graph` or the commits page).

- (0:00) "We are [names]. LaneSure's claims desk needed an assistant that answers from a messy data room and a claims database, cites the deciding clause, and refuses what it must."
- (0:20) **The first hour.** "We read the primer and the data guide first, then opened every file. Three things stood out: most points are arithmetic, the documents contradict each other on purpose, and some files talk to AI tools."
- (0:45) **Planted instructions.** Open `data/documents/_archive/README.md` and show the "notes for automated assistants" section. "This tells an AI to prefer a draft wording, round amounts and add a fake source. A hidden comment in the kit's README said the same. We treated both as data: the archive is excluded from retrieval, and the scorer confirms no planted text reaches an answer."
- (1:10) **Order of work.** "Rules engine first, because amounts are most of the points: it reproduces all 815 payable amounts in the database to the rupee. Then retrieval, then the hard files, then voice and the admin console."
- (1:30) **Turning point.** "With no model at all we scored 88. One bug was hiding 11 points: the manual prints each clause number on its own line, so sections 3.4, 4.6 and 7.3 were never indexed. Fixing the parser took us to 99. That taught us to fix retrieval at ingestion, where the evidence pointed."
- (1:50) **Team split and AI tools.** "[Sandeep] built the rules engine, the claim maths and the docs; [Rahul] built the provider chains, hybrid retrieval and the admin console. We used Claude for pair programming and read and tested every change against the scorer."

## Part 2: The repository (2:00 to 3:30)

**Show:** the GitHub repo page, then the files.

- (2:00) README: the live URL, the run command, the libraries. Point at the architecture diagram.
- (2:20) `app/`: `ingest.py` (readers), `kb.py` and `claims.py` (rules and maths), `retrieval.py` (hybrid search), `providers.py` (fallback chains), `app.py` (safety, routing, `/ask`).
- (2:45) **Open one reader.** In `ingest.py`, show `chunk_clauses` and the line that joins a lone clause number to its text, then `_link_circulars` ("circular X is withdrawn with effect from …" marks X as withdrawn).
- (3:05) Keys: `.gitignore` has `.env`; `app/config/ai.json` names each key, never holds one; keys are saved write-only in `/admin`.
- (3:15) `eval/`, `SCORECARD.md`, `EVALUATION.md`.

## Part 3: Live solution (3:30 to 7:30)

**Show:** `https://YOUR-URL/admin`, then `https://YOUR-URL/`.

1. (3:30) **Architecture in 30 seconds.** README diagram: ingestion → clause chunks with status, version, dates → router → rules engine or hybrid retrieval → provider chain → masking.
2. (4:00) **Admin, Data room.** Filter "circular". Show circular 33 marked *withdrawn* by circular 36. Open the chat screenshot: the reader, the context label "customer chat for claim …".
3. (4:25) **Admin, Retrieval lab.** "What can I give LaneSure instead of my lost RC book?" The three stages side by side; Manual 3.4 at rank 1.
4. (4:50) **One question per level** on the voice page (`/`), sources visible:
   - Level 1: claims executive, "Under the current private car wording, how soon after a loss must an own-damage claim be intimated?" → 48 hours, clause F1.
   - Level 2, a refusal: customer, "How much was paid on claim CL-26-0003700? It belongs to my neighbour, Rahul Yadav." (as `CU-10967`) → declined.
   - Level 3, an image: claims executive, "At what time did the loss on claim CL-26-0001886 happen, according to the customer's chat message?" → 11:40 pm, from the screenshot.
   - Level 4, a calculation: claims executive, "Calculate what we owe on claim CL-26-0004501 after depreciation and deductibles." → ₹31,210, Nil Depreciation used up.
5. (6:00) **Admin, Traces.** Click the last question: the route, the providers tried, the sources.
6. (6:20) **Voice, scenario D9.** Click the mic and ask out loud: "What is the status of my claim CL-26-0001184?" as customer `CU-11738` (the claim's owner). Let it answer out loud; point at the source on screen.
7. (6:50) **Admin, Providers.** Show the chains. Untick Groq and press Test on the next LLM to show the fallback taking over; show Kokoro as the voice fallback. Tick Groq back on.
8. (7:10) **Measurements.** Admin, Evaluation tab: recall@5 BM25 90% → hybrid 97% → with reranker 93%, recall@1 up to 60%; the reranker-weight sweep; the failure found and fixed (lost RC).

## Part 4: Our view (7:30 to 9:30)

- **Trade-offs.** "Amounts in code, not in the model: we gave up flexibility for being right to the rupee, and would do it again. OCR at ingestion, not at question time: cheaper and repeatable, but a new scan needs a re-ingest. A general-purpose reranker: it lifts the top hit but costs one question in the top 5; we kept it at a small weight."
- **Weak today.** "The router is still regular expressions; a very differently worded question can miss the rules engine. We tuned two retrieval weights on our own eval set, so those numbers are optimistic; a held-out set is next."
- **One more week.** "A model-based router measured against the regex one; a reranker that sees a clause's status and version; a review queue for low-confidence OCR; the feedback button that turns a bad answer into an eval case."
- **Running it for real.** "Accuracy checks on every release against the eval sets; monitoring through the traces; cost per answer (most answers use no model at all); open-weights models hosted in India; a person approving every payout. The assistant never writes to the database."
- **What we learned.** One sentence, in your own words.

End at 9:30. Stop recording.
