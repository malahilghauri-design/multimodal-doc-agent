# Architecture

![Pipeline](figures/architecture.svg)

The pipeline has four stages: ingest a PDF into one evidence index,
retrieve the top 3 items with hybrid search and modality routing, answer
extractively with citations, and evaluate against a hand-written QA set.
Evaluation figures are in [figures/recall_at_k.png](figures/recall_at_k.png)
and [figures/per_modality.png](figures/per_modality.png); the error
analysis is in the README.

## Pipeline

```
PDF -> ingest -> evidence.jsonl -> Retriever -> answer
                                        |
                                   QA evaluation
```

## Ingestion (`src/ingest.py`)

PyMuPDF parses the PDF page by page. Three kinds of evidence are built:

- **Text**: one item per paragraph block (from the page block structure),
  with its page number. Short fragments and caption lines are skipped.
- **Table**: detected with `page.find_tables()`, rendered as markdown,
  and matched to the closest caption above it on the same page. The
  caption gives the reference (for example "Table 1").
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

## Answering (`src/answer.py`)

Extractive only. The top-k evidence items are quoted with a citation of
the form `[Table 1, p. 7]` or `[Figure 2, p. 4]`. For a table, the row
that names the queried model or method is quoted so the exact numbers
appear. If no evidence passes the relevance threshold (TF-IDF cosine
below 0.05), the agent says it could not find evidence instead of
guessing.

## Evaluation (`src/evaluate.py`)

A hand-written QA set (`data/qa.json`, 12 questions) with a gold
evidence id, gold citations, and an expected value per question. Metrics
are recall@k, citation precision, and answer hit rate. A text-only
baseline (same retriever, text evidence only) is run for comparison.
