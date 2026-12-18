# Evaluation

Everything below was measured on a laptop CPU (Windows, Python 3.12) unless it says otherwise. Commands to reproduce are at the end of each section.

## Scorecard

**101 of 110 checked points with no language model configured at all** (Level 1: 7/7, Level 2: 22/28, Level 3: 48/51, Level 4: 24/24). Amounts, dates, limits, approvals, masking and refusals are worked out in code from rules read out of the documents, so they do not depend on a model or its quota.

The final `SCORECARD.md` is produced against the live URL, as the brief requires. Still failing without a model, and why:

| Scenario | Why it fails without a model | What fixes it |
|---|---|---|
| A4 Not in the data | Deciding that a rule is absent needs judgement; the no-model fallback quotes the nearest passage | The model, told which question words no document uses (hint in `doc_answer`) |
| F2 Manual against wording | The answer ("no cap") is an inference across two documents | The model, with both clauses in its context |
| F5 Different words, same rule | The deciding clause (Manual 3.4) is retrieved, but the no-model fallback quotes only the top passage | The model, which sees the top 8 plus linked clauses |
| E7 Protected SIU file | The password is a secret set on the host, not read from the data room | `SIU_PDF_PASSWORD` set as a secret |

## Retrieval

Measured on its own, apart from answers: `eval/retrieval.jsonl` holds 30 questions, each with the file and clause that decides it, across text PDFs, scans, images, audio, spreadsheets and Word. The script checks that every piece of ground truth matches a real chunk before it measures.

| Stage | Recall@1 | Recall@5 |
|---|---|---|
| BM25 only, after metadata filters | 53% | 90% |
| + bge-small embeddings, fused by reciprocal rank (weight 0.5) | 47% | **97%** |
| + bge-reranker-base cross-encoder (weight 0.15, top 12), full pipeline | **60%** | 93% |

Recall@5 by kind of source, full pipeline: audio 100% (1), images 100% (3), scans 100% (3), spreadsheets 100% (2), Word 100% (3), text PDFs 89% (18). The remaining misses are R03 (Nil Depreciation and tyres), which ranks 8th and so is still inside the 8 chunks the model reads, and R30 ("Cap on consumables under the newest wording?"), which is not in the top 8 at all: the add-on wording's clause K2 and the manual's section 6.3 outrank wording clause C4A. For a payable amount this does not matter, because the consumables cap is read by the rules engine (scenario D7 passes), but a terse question like R30 sent to the model would miss its clause.

### Changes measured, before and after

Each row is one change, measured on the same 30 questions (recall@5 of the full pipeline unless noted):

| Change | Before | After | Kept? |
|---|---|---|---|
| Join a clause number printed alone on its line to its text (the manual had 16 chunks, now 120) | 88 points | 99 points | Yes |
| Cross-encoder weight in the final order: 0.65 → 0.15 (sweep: 0 / 0.15 / 0.3 / 0.45 / 0.65) | 73% (R@1 63%) | 83% (R@1 57%) | Yes |
| Context label on chunks from typed folders ("customer chat for claim ..."), file names out of chunk text, withdrawn circulars marked withdrawn. *Includes the R20 ground-truth correction below, one question of the seven points* | 83% | 90% | Yes |
| One copy of each wording clause when no policy version is known | (included above) | | Yes |
| Whole-document chunk only when the paragraphs did not split the file (hybrid, no reranker) | 90% | 93% | Yes |
| Embedding weight in rank fusion: 1.0 → 0.5 (hybrid, no reranker) | 93% | 97% | Yes |

The ground truth for one question (R20) was wrong in the first version of the set: it pointed at circular LS/CL/2026/33, which circular 36 withdraws. Diagnosing that miss is what exposed that **every circular was marked in force**, including withdrawn ones; the fix now reads "circular X is withdrawn with effect from <date>" and changes X's status.

### A failure found and fixed

BM25 alone ranked the deciding clause first for "What can I give LaneSure instead of my lost RC book?", but the hybrid pipeline dropped it out of the top 5. The trace in the Retrieval lab showed why: "RC" matched the file name `20_Rate_Card_Addendum_RC-2027-01`, which was being written into chunk text, and three identical copies of clause F6 from wording versions 3, 4 and 5 filled the top. Removing file names from chunk text and keeping one copy of each clause put Manual section 3.4 back at rank 1.

### What these numbers do not show

- **Two weights were tuned on this same set.** With 30 questions each one is 3.3 points, so the difference between 93% and 97% is one question. A held-out set written by someone who has not seen the tuning is the next step.
- The reranker is a general English model. It moves the right clause to rank 1 more often but loses one question from the top 5. It is kept because the answer cites the most decisive chunk first; with more time, a reranker that sees the chunk's status and version would be the better fix.

Run: `python eval/retrieval_eval.py` (writes `eval/retrieval_results.md`).

## Your own tests

`eval/retrieval.jsonl`: 30 retrieval questions, chosen to cover every kind of source and the traps in the data room (a withdrawn circular, three wording versions, Hinglish, plain-word paraphrases of clause language, another insurer's papers). Run with `python eval/retrieval_eval.py`.

## Anything else measured

| What | Result |
|---|---|
| Start-up (ingest 107 files from cache, embed 957 chunks, load reranker) | 20 s |
| Answer time, rules engine (amounts, status, garages, approvals) | under 50 ms |
| Answer time, document questions (hybrid retrieval and reranker, before the model) | 3 to 6 s |
| Helpline recording, pocketsphinx (the kit's offline engine) | unusable: "ranger general insurance ... he fell to six zero" |
| Helpline recording, faster-whisper base.en (local, open source) | claim number, call date "Wednesday, 9 December" and the complaint intact; 11 s |
| Chat screenshot, PaddleOCR models via RapidOCR (local) | every line read, including "11:40 pm"; 12 s with model load |
| Handwritten field note, PaddleOCR via RapidOCR | both odometer figures read; the strike-through itself is not visible to OCR, which is why the vision model is first in the chain |
| Kokoro-82M text to speech (local) | one sentence in 10 s including model load |
