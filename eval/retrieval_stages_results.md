# Retrieval results (30 questions)

| Stage | Recall@1 | Recall@5 |
|---|---|---|
| bm25 | 53% | 90% |
| +embeddings | 47% | 97% |
| +reranker (full) | 60% | 93% |

## Recall@5 by kind of source

| Source type | n | bm25 | +embeddings | +reranker (full) |
|---|---|---|---|---|
| audio | 1 | 100% | 100% | 100% |
| image | 3 | 67% | 100% | 100% |
| scan | 3 | 100% | 100% | 100% |
| spreadsheet | 2 | 100% | 100% | 100% |
| text pdf | 18 | 89% | 94% | 89% |
| word | 3 | 100% | 100% | 100% |

## Misses with the full pipeline

- R03: Does Nil Depreciation cover the tyres?
- R30: Cap on consumables under the newest wording?
