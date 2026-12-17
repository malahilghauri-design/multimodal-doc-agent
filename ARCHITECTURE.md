# Architecture

![Pipeline](figures/architecture.svg)

The pipeline has five stages: ingest a PDF into one evidence index,
retrieve the top 10 items with hybrid search and modality routing,
rerank them with a cross-encoder, answer extractively with citations,
and evaluate against a hand-written QA set.
Evaluation figures are in [figures/recall_at_k.png](figures/recall_at_k.png)
and [figures/per_modality.png](figures/per_modality.png); the error
analysis is in the README.

## Pipeline

```
PDF -> ingest -> evidence.jsonl -> Retriever -> reranker -> answer
                                        |
                                   QA evaluation
```

## Ingestion (`src/ingest.py`)

PyMuPDF parses the PDF page by page. Three kinds of evidence are built:

- **Text**: one item per paragraph block (from the page block structure),
  with its page number. Short fragments and caption lines are skipped.
- **Table**: detected with `page.find_tables()`, rendered as markdown,
  and matched to the nearest caption above or below it on the same
  page, by vertical gap. In this paper the caption sits just below
  its table. The caption gives the reference (for example "Table 1").
- **Figure**: one item per distinct figure number. The text is the caption
  plus the paragraph that discusses the figure. This paper's figures are
  vector drawings, not embedded raster images, so there are no pixels to
  describe; the caption plus context is the honest representation.

Each evidence item has an id, a kind, a page, a reference, and text.

## Retrieval (`src/retrieve.py`)

Two lexical rankers are fused with reciprocal rank fusion (RRF, k=60):

- **TF-IDF cosine** (scikit-learn), over a focused search text.
- **BM25**, implemented here, which normalises for document length.

The search text is focused, not the full evidence text. For a table it
is the reference, title, column headers, and row labels, so a value
question matches the table instead of drowning in numbers. For text and
figures it is the reference plus the text.

Modality routing boosts the right kind of evidence:

- A query that names a specific figure or table ("Figure 2") boosts that
  exact reference by 3x.
- A query that mentions a modality ("table", "figure", "chart") boosts
  that kind by 1.5x.
- A value-seeking query (accuracy, score, overall, how many) boosts
  tables by 1.5x, because numbers live in tables.

The boost values, the RRF k, and the choice of rankers are constructor
arguments of `Retriever` (`rrf_k`, `specific_boost`, `modality_boost`,
`value_boost`, `use_tfidf`, `use_bm25`), so the ablation script can vary
them without editing code. The defaults are the shipped settings.

## Reranking (`src/rerank.py`)

The top 10 lexical hits are re-ordered by a cross-encoder,
cross-encoder/ms-marco-MiniLM-L-6-v2, run as ONNX on CPU. Each candidate
gets a passage score (whole candidate text) and a sentence score (its
best-scoring single sentence). The final score is 0.5 times the
normalised lexical RRF score plus 0.5 times the larger of the two
normalised cross-encoder scores. The two cross-encoder signals are
complementary on this QA set: the passage score fixes the "four
categories" question and the sentence score fixes the "random guessing"
question. The blend was chosen on the same 12 questions it is measured
on, so it needs a held-out question set before it can be called general.
A bi-encoder reranker was tried first (all-MiniLM-L6-v2) and made
recall@3 worse (0.417 whole-passage cosine, 0.750 blended), because a
short question against a long paragraph dilutes the match. Reranking is
optional: `python -m scripts.run_evaluation --no-rerank` reproduces the
lexical-only numbers.

## Answering (`src/answer.py`)

Extractive only. The top-k evidence items are quoted with a citation of
the form `[Table 1, p. 7]` or `[Figure 2, p. 4]`. Text items cite as
`[p. 3]`: their reference already is the page, so no page is appended
(see `format_citation` in `src/answer.py`). For a table, the row
that names the queried model or method is quoted so the exact numbers
appear. For a text paragraph, the sentence sharing the most words with
the question is quoted instead of always the first 300 characters: in a
long paragraph the answer can sit after the cut point, for example the
random-guessing comparison at the end of the abstract. Figure answers
still quote from the start, because the figure title is the answer. If
no evidence passes the relevance threshold (TF-IDF cosine
below 0.05), the agent says it could not find evidence instead of
guessing.

## Evaluation (`src/evaluate.py`)

A hand-written QA set (`data/qa.json`, 12 questions) with a gold
evidence id, gold citations, and an expected value per question. Metrics
are recall@k, citation precision, and answer hit rate. A text-only
baseline (same retriever, text evidence only) is run for comparison.
Every reported mean carries a 95 percent confidence interval from a
percentile bootstrap over questions (10,000 resamples, seed 42; see
`bootstrap_ci` in `src/evaluate.py`). With 12 questions the intervals
are wide, and that width is part of the result. When the reranker is
used, the headline metrics are the reranked run and the lexical-only
run is kept alongside it under the `lexical_` keys in
`results/results.json`, so the before/after comparison is measured on
the same questions.

## Documentation pass 17 Dec 2026
Reranked recall@3 1.000, citation precision 0.347, McNemar p=0.500.
