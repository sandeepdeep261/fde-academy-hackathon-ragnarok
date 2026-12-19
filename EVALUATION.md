# Evaluation

All numbers below are reproducible with the commands shown.

## Scorecard

From [SCORECARD.md](SCORECARD.md) (`tools/runner.py` + `tools/score.py`):

| Run | Points | Level 1 | Level 2 | Level 3 | Level 4 |
|---|---|---|---|---|---|
| Rules engine only, no model key | **102 of 110** | 7/7 | 20/28 | 51/51 | 24/24 |
| With the free model chain (Groq gpt-oss-120b), before the retrieval upgrades below were merged | **108 of 110** | 7/7 | 26/28 | 51/51 | 24/24 |
| Rules engine and the merged retrieval upgrades (embeddings, reranker, manual sections), no model key | **103 of 110** | 7/7 | 24/28 | 48/51 | 24/24 |

Without a model, the four scenarios still failing are open document questions that need reading comprehension: A4 (no rule for electric cars, must say not found), E10 (SOP update interval, ignoring a tracked change), F4 (only another insurer's wording has a hospitalisation rule) and F5 (DigiLocker or a certified copy instead of a lost RC). The model answers all four. In the model run, the one miss was F2: the model believed the claims manual's ₹50,000 Engine Protect cap, although the add-on wording sets no cap and the wording prevails (Manual 2.1). We moved that check into code, so F2 no longer depends on the model: the add-on's own clauses are read first, and a manual figure is shown together with the rule that overrides it. Retrieval already puts the deciding clause in the top 3 for each of them (see below); the model writes the answer and cites the chunk.

Voice (D9, 4 points) is shown in the video: the page at `/` takes the question by speech (browser speech recognition, or Whisper through `/transcribe`), reads the answer aloud and shows its sources.

## Retrieval

`python eval/retrieval_eval.py` — 40 questions written by us in different words from the scenarios (paraphrases, Hinglish, questions about rules no scenario asks about), each with the file and clause that decides it (`eval/retrieval_questions.jsonl`).

| Design | Recall at 5 |
|---|---|
| A. Starter: one chunk per PDF page, BM25, no filters (a page counts as a hit for every clause id printed on it) | 70% (28/40) |
| B. Clause-level chunks, BM25 | 75% (30/40) |
| C. Ours: clause chunks + domain glossary + metadata filter + authority rerank + cross-reference following | **92% (37/40)** |

The three misses in C are two paraphrases with no shared words ("accident at midnight … inspection in person" for Manual 4.7; "how many claims a year" for add-on N3) and the Hinglish tyre question (which the rules engine answers correctly anyway, D2). Embeddings and a reranker were then added for exactly these and measured stage by stage: see *Retrieval stages* below.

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

### Retrieval stages: embeddings and a reranker, measured

A second set, `eval/retrieval_stages.jsonl`, has 30 questions across every kind of source, each with its deciding file and clause; `python eval/retrieval_stages.py` checks every piece of ground truth against a real chunk, then measures each stage of the pipeline on the same questions.

| Stage | Recall@1 | Recall@5 |
|---|---|---|
| BM25 only, after metadata filters | 53% | 90% |
| + bge-small embeddings, fused by reciprocal rank (weight 0.5) | 47% | **97%** |
| + bge-reranker-base cross-encoder (weight 0.15, top 12): the full pipeline | **60%** | 93% |

By kind of source, full pipeline: audio 1/1, images 3/3, scans 3/3, spreadsheets 2/2, Word 3/3, text PDFs 16/18.

| Change | Before | After | Kept? |
|---|---|---|---|
| Join a clause number printed alone on its line to its text (the manual had 16 chunks, now 120) | 88 points | 99 points | Yes |
| Cross-encoder weight in the final order, by sweep (0 / 0.15 / 0.3 / 0.45 / 0.65) | 0.65: R@5 73%, R@1 63% | 0.15: R@5 83%, R@1 57% | Yes |
| Context label on chunks from typed folders, file names out of chunk text, withdrawn circulars marked withdrawn (includes one corrected ground truth, R20) | R@5 83% | 90% | Yes |
| Whole-document chunk only when paragraphs did not split the file (hybrid, no reranker) | 90% | 93% | Yes |
| Embedding weight in rank fusion 1.0 → 0.5 (hybrid, no reranker) | 93% | 97% | Yes |

**A failure found and fixed.** BM25 ranked Manual 3.4 first for "What can I give LaneSure instead of my lost RC book?", but the hybrid pipeline dropped it out of the top 5. The Retrieval lab in `/admin` showed why: "RC" matched the file name `20_Rate_Card_Addendum_RC-2027-01`, which was written into chunk text, and three identical copies of clause F6 from wording versions 3, 4 and 5 filled the top. Removing file names from chunk text and keeping one copy of each clause put Manual 3.4 back at rank 1. Diagnosing another miss showed that every circular was marked in force, including circular 33, which circular 36 withdraws.

**What these numbers do not show.** Two weights were tuned on these same 30 questions (one question is 3.3 points), so they are optimistic; a held-out set is the next step. R30 ("Cap on consumables under the newest wording?") is not in the top 8 the model reads; the rules engine answers the cap itself (D7), but a terse question sent to the model would miss its clause.

## Your own tests

- `eval/questions.jsonl` + `eval/key.jsonl`: 15 questions about other claims, garages, cities and wordings than the scenarios (a constructive total loss's approver, a bulletin correction, Thane not being a Metro City, a v3 policy's reporting period, masking an email, a question injection). Run: `python tools/runner.py --url http://127.0.0.1:8000/ask --questions eval/questions.jsonl --out eval/answers.jsonl && python tools/score.py --key eval/key.jsonl --answers eval/answers.jsonl` → **31 of 31** points.
- `eval/variants.jsonl`: **77 reworded questions**, one or two per official scenario: same person, same facts, other words, so the official key applies. `python eval/run_variants.py` (without AI) and `python eval/run_variants.py --ai --cloud-first` (with AI) score them with `tools/score.py`. 

  | Router | Official 44, without AI | Official 44, with AI | Reworded 77, without AI | Reworded 77, with AI |
  |---|---|---|---|---|
  | Pattern router only | 107 of 110 | 107 of 110 | 164 of 195 | 166 of 195 |
  | LangGraph router (`app/router_graph.py`) | 107 of 110 | 107 of 110 | 165 of 195 | **192 of 195** |

  Before the graph only 10 of the 77 reworded questions reached a model: the pattern router answered the rest, and where a pattern half-matched it answered the wrong question with confidence ("Which role can sign off…" got the payable amount, "Has … been settled yet?" got the payable amount, "I need you to sanction…" was not declined). With a cloud model ready, the graph first has the model say what is being asked (intent, claim, a clear restatement) and then sends it to the rules handler written for that question; amounts, dates and access are still worked out in code. The two answers left wrong with AI are the SIU questions, which need the SIU password. Without a model the pattern router runs alone, so the no-AI score shows what the rules carry by themselves. (One no-AI point came from a general fix found here: a yes/no question that starts with "If …," is answered yes or no.)
- `eval/hinglish.jsonl`: **30 Hinglish questions** (Hindi and English mixed, in Roman script) from customers, executives and managers, each a version of an official scenario. `VSET=eval/hinglish.jsonl` with the same scorer: without AI **44 of 68** points (18 of 30): the patterns are English, so about a third of mixed-language questions miss. With AI (the LangGraph router restates the question in English first) **68 of 68** (30 of 30).
- `python eval/langsmith_eval.py`: uploads the official and the reworded questions to LangSmith as datasets (`lanesure-official`, `lanesure-reworded`) and runs each with AI and without AI as LangSmith experiments, checked by the kit's own scorer (a `correct` score per answer and a `points` summary per experiment), so the two modes can be compared question by question. Needs `LANGSMITH_API_KEY`.
- `python eval/payable_check.py`: the payable engine against every payable amount recorded in the database → **815 of 815** reproduced to the rupee (Nil Depreciation counting, consumables caps, E4 on flood engines, total losses, all three wording versions).
- `python eval/retrieval_eval.py`: recall at 5 as above.
- `python eval/retrieval_stages.py`: recall at 1 and 5 by retrieval stage and by kind of source, as above.

## One improvement you measured

| What you changed | Points before | Points after | Kept? |
|---|---|---|---|
| OCR full-page scans at 150 dpi in single-block mode instead of 200 dpi auto (the ₹ sign was read as "2", so circular 44's limit became ₹21,00,000) | 96 | 97 (E1 handled) | Yes |
| OCR images inside PDFs with the better of two page-segmentation modes (single-block mode garbled the addendum's table) | 97 | 100 (E6 handled) | Yes |
| Retrieval: metadata filter + glossary + link following | recall@5 75% | 92% | Yes |

## Anything else you measured

- Answer time: rule-based answers take under 100 ms on a laptop; model answers depend on the provider (Groq: about 1–3 s). Start-up reads the whole data room in about 4 s with the OCR cache, about 15 s without it.
- Legibility test: share of words not in the data room's vocabulary: illegible fax 86%, legible scans 21–44%. Threshold 50%.
- Start-up with embeddings and the reranker: about 20 s; document questions take 3 to 6 s on a laptop CPU before the model; rule-based answers stay under 50 ms.
- Open-source fallbacks on the real files, laptop CPU: the helpline recording with faster-whisper base.en kept the claim number and the call date "Wednesday, 9 December" (11 s; the pocketsphinx engine produced gibberish); the chat screenshot with PaddleOCR's models through RapidOCR read every line including "11:40 pm" (12 s with model load); Kokoro-82M speaks a sentence in about 10 s including model load.
