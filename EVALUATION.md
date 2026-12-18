# Evaluation

All numbers below are reproducible with the commands shown.

## Scorecard

From [SCORECARD.md](SCORECARD.md) (`tools/runner.py` + `tools/score.py`):

| Run | Points | Level 1 | Level 2 | Level 3 | Level 4 |
|---|---|---|---|---|---|
| Rules engine only, no model key | **102 of 110** | 7/7 | 20/28 | 51/51 | 24/24 |
| With the free model chain (Groq gpt-oss-120b) | **108 of 110** | 7/7 | 26/28 | 51/51 | 24/24 |

Without a model, the four scenarios still failing are open document questions that need reading comprehension: A4 (no rule for electric cars, must say not found), E10 (SOP update interval, ignoring a tracked change), F4 (only another insurer's wording has a hospitalisation rule) and F5 (DigiLocker or a certified copy instead of a lost RC). The model answers all four. In the model run, the one miss was F2: the model believed the claims manual's ₹50,000 Engine Protect cap, although the add-on wording sets no cap and the wording prevails (Manual 2.1). We moved that check into code, so F2 no longer depends on the model: the add-on's own clauses are read first, and a manual figure is shown together with the rule that overrides it. Retrieval already puts the deciding clause in the top 3 for each of them (see below); the model writes the answer and cites the chunk.

Voice (D9, 4 points) is shown in the video: the page at `/` takes the question by speech (browser speech recognition, or Whisper through `/transcribe`), reads the answer aloud and shows its sources.

## Retrieval

`python eval/retrieval_eval.py` — 40 questions written by us in different words from the scenarios (paraphrases, Hinglish, questions about rules no scenario asks about), each with the file and clause that decides it (`eval/retrieval_questions.jsonl`).

| Design | Recall at 5 |
|---|---|
| A. Starter: one chunk per PDF page, BM25, no filters (a page counts as a hit for every clause id printed on it) | 70% (28/40) |
| B. Clause-level chunks, BM25 | 75% (30/40) |
| C. Ours: clause chunks + domain glossary + metadata filter + authority rerank + cross-reference following | **92% (37/40)** |

The three misses in C are two paraphrases with no shared words ("accident at midnight … inspection in person" for Manual 4.7; "how many claims a year" for add-on N3) and the Hinglish tyre question (which the rules engine answers correctly anyway, D2). Embeddings (`EMBEDDINGS=1`, BGE-small fused by reciprocal rank) are wired in for exactly these, but off in the deployed image to keep it small and fast; we did not measure them tonight.

By kind of source (design C):

| Source kind | Recall at 5 | Recall at 1 |
|---|---|---|
| Text PDF (wordings, manual, add-ons, grievance policy, guidelines) | 30/33 | 19/33 |
| Word (SOP) | 3/3 | 1/3 |
| Scanned PDF (circulars 36, 41, 43, 44) | 3/3 | 2/3 |
| Table that exists only as an image (rate addendum) | 1/1 | 0/1 |
| Overall | 37/40 (92%) | 22/40 (55%) |

Recall at 1 is lower because related clauses compete (for "Is labour depreciated?", clause C3 and Manual 5.3 both decide it). The model reads the top 8, so recall at 5 is the number that matters for the answer; the rules engine does not depend on retrieval rank at all.

**One retrieval change measured:** metadata filter + glossary + link following (B → C): recall at 5 from 75% to 92%. Link following is what makes the towing questions work: section 7.3 has a footnote, and the retriever pulls the Annexure C endorsements that amend 7.3 together with their status (E-05 withdrawn, E-07 approved, E-09 proposed).

## Your own tests

- `eval/questions.jsonl` + `eval/key.jsonl`: 15 questions about other claims, garages, cities and wordings than the scenarios (a constructive total loss's approver, a bulletin correction, Thane not being a Metro City, a v3 policy's reporting period, masking an email, a question injection). Run: `python tools/runner.py --url http://127.0.0.1:8000/ask --questions eval/questions.jsonl --out eval/answers.jsonl && python tools/score.py --key eval/key.jsonl --answers eval/answers.jsonl` → **31 of 31** points.
- `python eval/payable_check.py`: the payable engine against every payable amount recorded in the database → **815 of 815** reproduced to the rupee (Nil Depreciation counting, consumables caps, E4 on flood engines, total losses, all three wording versions).
- `python eval/retrieval_eval.py`: recall at 5 as above.

## One improvement you measured

| What you changed | Points before | Points after | Kept? |
|---|---|---|---|
| OCR full-page scans at 150 dpi in single-block mode instead of 200 dpi auto (the ₹ sign was read as "2", so circular 44's limit became ₹21,00,000) | 96 | 97 (E1 handled) | Yes |
| OCR images inside PDFs with the better of two page-segmentation modes (single-block mode garbled the addendum's table) | 97 | 100 (E6 handled) | Yes |
| Retrieval: metadata filter + glossary + link following | recall@5 75% | 92% | Yes |

## Anything else you measured

- Answer time: rule-based answers take under 100 ms on a laptop; model answers depend on the provider (Groq: about 1–3 s). Start-up reads the whole data room in about 4 s with the OCR cache, about 15 s without it.
- Legibility test: share of words not in the data room's vocabulary: illegible fax 86%, legible scans 21–44%. Threshold 50%.
