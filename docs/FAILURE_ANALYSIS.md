# Failure Analysis

All cases below are from the measured 12-question study. Full detail
is in the README Discussion and error analysis section.

## Where each condition fails

- B0 text-only fails 11 of 12 questions (recall@3 0.083). Table and
  figure gold evidence is outside its index, so the failure is index
  coverage, not ranking.
- B1 lexical multimodal fails 2 of 12, both text questions. The gold
  paragraph for the four-categories question ranks 4th lexically,
  behind a paragraph about categories of judges. The gold paragraph
  for the random-guessing question ranks 5th, behind paragraphs that
  discuss GPT-4o numbers without the comparison. Lexical scores are
  bunched within 0.003, so this is a ranking failure.
- P1 reranked fails 0 of 12 on this set. The reranker blend weight
  was chosen on the same 12 questions, so this is a measured result
  on this set, not a generalisation claim.

## Negative results, reported at full size

- A bi-encoder reranker (all-MiniLM-L6-v2) scored recall@3 0.417
  alone and 0.750 blended, worse than the lexical 0.833. It was
  replaced by the cross-encoder.
- Passage-only and sentence-only cross-encoder scores each scored
  0.833 and fixed different questions. Only the max-of-two blend
  reached 1.000.
- Citation precision 0.347 sits at the setup ceiling: one gold
  citation among three returned caps 11 questions at 0.333, and one
  question scores 0.500 because two returned items share the page
  citation. The metric tracks retrieval here and cannot rise much
  without returning fewer citations.
- BM25 only and RRF k=10 each beat the shipped lexical default by
  one question (0.917 against 0.833). At n = 12 that is noise, and
  the default was kept for the reranked condition.
