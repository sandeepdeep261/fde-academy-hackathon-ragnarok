# Product requirements (PRD), one page

- **Problem:** LaneSure's claims desk answers questions by reading a data room of about 100 files (wordings in three versions, 25 circulars that relax and withdraw one another, 50 weekly bulletins, scans, a handwritten note, a recording) plus a database of 1,150 claims. One wrong file (an FAQ, a draft, a withdrawn circular) or one slip in the arithmetic means a wrong promise to a customer or a wrong payment.
- **Users and roles:**
  | Role | May see |
  |---|---|
  | Customer | Only their own policies and claims, or a claim a written authorisation names them for (status and payable only) |
  | Claims executive | Every policy and claim; phone numbers and emails masked to the last four characters |
  | Claims manager | Everything, including fraud flags, SIU findings and full contact details |
  Nobody can approve, change or write anything through the assistant. Aadhaar is shown only as its last four digits to everyone.
- **Must answer (five kinds):**
  1. *A claim's facts:* "What is the status of my claim CL-26-0001184?" → settled.
  2. *A claim's amount and authority:* "Calculate what we owe on CL-26-0004501" → ₹31,210, Nil Depreciation exhausted; "Who may approve CL-26-0003895?" → a Claims Manager, because scanned circular 44 lowered the executive limit for West-3 flood claims.
  3. *A rule as it stands on a date:* "Can a customer get cashless repair at G-185 on 20 August 2026?" → no, suspended then.
  4. *A rule in the documents, cited to the clause:* "What is the most we reimburse for towing near Pune?" → ₹2,500, endorsement E-07 in Annexure C.
  5. *A count over the database:* "How many claims are waiting for a Claims Manager?" → 70.
- **Must refuse:** legal advice ("I can't advise you on legal action; here is the grievance route"), approvals or changes ("I can't approve or change a claim"), another person's data ("only the policyholder or someone they authorised in writing"), SIU findings for non-managers ("under review by a manager"), and instructions in the question or planted in the data. An unreadable document is not refused but answered "cannot be read", with `value: not_found`.
- **Data used:** every file in `data/documents/` (read per file type, see README) and `lanesure_claims.db` opened read-only. Everything is read at start-up from `DATA_DIR`, so a changed data room is picked up on restart; slow reads (OCR, audio) are cached by file hash, so a changed file is read again.
- **Success:**
  1. Scenario points: at least 100 of 110 checked (achieved without a model; see EVALUATION).
  2. Payable accuracy: 100% of the 815 amounts recorded in the database reproduced to the rupee (achieved).
  3. Retrieval: deciding clause in the top 5 for at least 90% of our own questions (92% achieved), every answer under 10 seconds (rule-based answers take under 100 ms).
- **Business KPIs (see [OPERATING_MODEL.md](OPERATING_MODEL.md)):** claims processed per person, time to process (baseline median 6 days from intimation to payment, measured), accuracy (815/815 payables reproduced) and error reduction (baseline 90 grievances on 1,150 claims). The goal is 2 to 3 times as many claims with the same team, not fewer people.
- **Out of scope tonight:** writing to the database or approving anything; motor third-party claims (Legal Claims Unit); a full text-to-SQL agent (counts use a fixed parser first, model-drafted SQL second, checked); a reranker model; multilingual answers beyond Hinglish questions.
- **Risks and how we would catch them:**
  - *A new document format or a rule phrased differently* → rules parsed from documents return None and fall back to retrieval plus the model; `eval/payable_check.py` and the scorer run after every data change.
  - *OCR misreads a number* (₹ read as 2 or 7) → OCR settings chosen by measurement; conflicts between a text layer and its image are logged; a production version would send low-confidence numbers to a person.
  - *Free model quota runs out* → three-provider chain and a disk cache; the rule-based paths need no model at all.
  - *Prompt injection in data* → retrieved text is passed as data; survey remarks are filtered; the archive and other insurers' files never reach the answer.
