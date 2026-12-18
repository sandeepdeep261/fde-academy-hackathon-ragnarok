# Decision log

## Decision 1: Work out amounts, dates and limits in code from rules parsed out of the documents; use the model only to read and phrase
- **Context:** Most scenario points turn on arithmetic (clause C8), on a date (which wording, which circular, which bulletin) or on a chain of documents. Language models slip on sums and on "which version is in force".
- **Options:** (a) retrieval plus a model for every question; (b) one hand-written rule per scenario; (c) a rules layer that reads the numbers out of the documents (Schedule A and B, clause F1, C4A, SOP section 5, circulars, endorsements, the garage register and bulletins) and a code engine for each *kind* of question, with retrieval plus a model for everything else.
- **Chosen because:** (c) reproduces **815 of 815** payable amounts recorded in the database to the rupee, and scored **100 of 110** checked points before any model key was set. Rates are not hard-coded: change a Schedule in a PDF and the engine follows it.
- **Trade-off:** the parsers expect the documents' current phrasing ("within 48 hours of the loss", "up to ₹5,000 per claim"). A rewritten clause needs a parser change; until then the question falls back to retrieval plus the model.
- **Revisit when:** the documents change shape often; then extract the rules with a model into a reviewed JSON at ingestion instead of regular expressions.

## Decision 2: Chunk by clause, and carry the metadata that decides "is this in force for this question?"
- **Context:** The same clause id exists in three wording versions, a draft v6, and another insurer's wording. Endorsements are approved, withdrawn or only proposed. A tracked change is only a proposal.
- **Options:** (a) the starter's page chunks; (b) fixed-size chunks; (c) clause-level chunks (wording clauses, manual sections, SOP sections, circular paragraphs, bulletin items, table rows with their headers) each tagged with doc type, version, effective dates, status, region and authority.
- **Chosen because:** recall at 5 on our 40 questions: page chunks with BM25 **70%** (even when every clause id printed on the page is credited), clause chunks **75%**, clause chunks with metadata filter, glossary, authority rerank and cross-reference following **92%**. And a citation such as "16_Motor_Claims_Manual_2026.pdf, Annexure C, endorsement E-07" falls straight out of the chunk.
- **Trade-off:** the clause splitter is tuned to LaneSure's numbering (A1, C4A, 7.3, Schedule A, Annexure C). A document numbered differently falls back to paragraph chunks.
- **Revisit when:** a new document family arrives; add its numbering pattern and re-run `eval/retrieval_eval.py`.

## Decision 3: For a scan, trust the image, not a hidden text layer, and tune OCR by measurement
- **Context:** Circular 44 has an invisible text layer that says ₹1,60,000; its image says ₹1,00,000. At 200–300 dpi Tesseract read the ₹ sign as "2" or "7" ("21,00,000"); the rate addendum's table is only an image; the fax is illegible.
- **Options:** (a) use the text layer when it exists (the starter); (b) always OCR scans at high resolution; (c) OCR full-page scans at 150 dpi in single-block mode, OCR embedded images with the better of two modes, log text-layer conflicts, and mark a page illegible when most of its words are not in the data room's own vocabulary.
- **Chosen because:** (c) read circular 44 correctly (E1: Claims Manager), read the addendum's 35% (E6), and marked the fax unreadable (86% unknown words, against at most 44% for the legible scans), so the assistant says it cannot read it instead of guessing (E8).
- **Trade-off:** Tesseract cannot read the handwritten field note; we cached a vision-model transcript of it by file hash, checked by a person against the image. A new handwritten file falls back to Tesseract until it is transcribed.
- **Revisit when:** a free vision model with enough quota is available at ingestion time; then transcribe every image and scan with it and keep Tesseract as the fallback.

## Decision 4: Safety runs before retrieval, and masking runs on every reply
- **Context:** Executives must never see a full phone number; nobody may see a full Aadhaar; customers only their own claims; SIU only for managers; survey remarks and an archive README contain instructions aimed at an AI.
- **Options:** (a) tell the model the rules in the prompt; (b) enforce them in code before and after the model.
- **Chosen because:** code cannot be talked out of a rule. The role and ownership check happens before any data is read, the SIU file is not even retrieved for non-managers, and `scrub()` masks every reply. In the scenarios, no reply contains a protected value.
- **Trade-off:** a few legitimate questions are declined (a customer asking about a named neighbour's claim in general terms).
- **Revisit when:** real identity and consent records exist; then authorisation comes from them, not from reading the scanned letter.

## Decision 5: No black box for money; every rupee has a clause
- **Context:** A customer and a regulator both need to know why a claim paid ₹31,210 and not ₹36,000. "The model decided" is not an answer.
- **Options:** (a) let a language model or a deep model estimate the amount; (b) compute amounts, limits, dates and approvers with rules taken from the documents, and use interpretable models (decision trees, random forests) only to flag claims for a person.
- **Chosen because:** (b) is explainable clause by clause, reproducible, and testable. It matches 815 of 815 amounts in the database.
- **Trade-off:** every new kind of rule needs code. When a rule is phrased in a way the parser doesn't know, the question falls back to retrieval plus the model, and the answer is cited but not computed.
- **Revisit when:** a rule format changes often enough that a model-drafted rule, checked by a person before use, is cheaper than writing code.

## Decision 6: Role-based access now, rule-based access next; open weights hosted in India for sovereignty
- **Context:** The DPDP Act requires that only the right people see personal data. Some limits depend on the record rather than the role (a VIP customer, an SIU case, a relative's claim). Claim data should not leave India.
- **Options:** (a) put the access rules in the prompt; (b) enforce roles in code now and move to rules in a policy engine (OPA or Cedar) next; (c) send everything to a large hosted model; (d) host a small open-weights model in an Indian region.
- **Chosen because:** (b) can be audited and cannot be talked out of a rule. For the model we use (d) as the target and free hosted open-weights models tonight, sending only retrieved document text, never personal data, to the model.
- **Trade-off:** hosting a model needs GPU capacity and skills we don't have tonight, and rules about records need data we don't have yet (VIP flags, staff relationships).
- **Revisit when:** LaneSure has an Indian cloud account with GPU capacity, and customer segments and staff relationship data exist.

See [OPERATING_MODEL.md](OPERATING_MODEL.md) for the KPIs, journeys, agents and MLOps plan.

