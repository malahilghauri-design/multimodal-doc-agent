# Multimodal Document Agent

Ask questions about a research paper and get answers that cite the exact
table or figure they came from. No vision model, no API key, no internet:
the whole agent runs offline on a laptop.

**Results on the JudgeBench paper (27 pages, 12 hand-written questions):
recall@3 0.833 and answer hit rate 0.833. The text-only baseline scores
recall@3 0.083, so keeping tables and figures in the index gives about
10x the recall. Citation precision is 0.278, below its 0.333 ceiling for
this setup, and the error analysis below explains why.**

![Pipeline](figures/architecture.svg)

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m scripts.ingest --pdf data/judgebench.pdf --out data/evidence.jsonl
python -m scripts.ask --evidence data/evidence.jsonl --question "What is the overall accuracy of GPT-4o with the vanilla prompt on JudgeBench?"
python -m scripts.run_evaluation
python -m pytest tests/ -q
```

The example question returns the Table 1 row with GPT-4o vanilla at
50.86, cited as `[Table 1, p. 7]`. Figures are regenerated with
`python -m scripts.plot_results` (needs `pip install -r requirements-dev.txt`).

## Motivation

Most RAG pipelines flatten a paper into plain text. Tables lose their
structure and figures lose their meaning, so a question about a number in
a table or a result in a figure gets a wrong or uncited answer. This
project asks how far a fully lexical, offline pipeline can go if tables
and figures are kept as first-class evidence instead of being flattened.

## Method

The test document is the JudgeBench paper (Tan et al. 2024, 27 pages).
PyMuPDF parses it page by page into one evidence index of 347 items:
335 text paragraphs, 8 tables rendered as structured markdown, and
4 figures represented by caption plus the paragraph that discusses them.
Figures in this paper are vector drawings, not embedded raster images,
so there are no pixels to describe; caption plus context is the honest
representation.

Retrieval is hybrid: TF-IDF cosine and BM25 (implemented here) fused by
reciprocal rank fusion with k=60. Modality routing boosts the right kind
of evidence: a query naming a specific figure or table ("Figure 2")
boosts that exact reference 3x, a query mentioning a modality ("table",
"figure", "chart") boosts that kind 1.5x, and a value-seeking query
("accuracy", "score", "how many") boosts tables 1.5x, because numbers
live in tables. Tables are searched on a focused text of reference,
title, column headers and row labels, not the full numeric grid.

Answering is extractive only. The top 3 evidence items are quoted with
a citation such as `[Table 1, p. 7]` or `[Figure 2, p. 4]`. For a table,
the row naming the queried model is quoted so the exact numbers appear.
If no evidence passes the relevance threshold (TF-IDF cosine below
0.05), the agent says it could not find evidence instead of guessing.
Full detail is in [ARCHITECTURE.md](ARCHITECTURE.md).

## Results

12 hand-written questions with a gold evidence id, gold citations and an
expected value each (`data/qa.json`). Recall@k is the fraction of
questions whose gold evidence is in the top k. Answer hit is the
fraction of answers containing the expected value. Citation precision is
the fraction of returned citations that are gold.

| Metric (k = 3) | Multimodal agent | Text-only baseline |
|---|---|---|
| Recall@3 | 0.833 | 0.083 |
| Answer hit rate | 0.833 | - |
| Citation precision | 0.278 | - |

The baseline uses the same retriever on text paragraphs alone, so the
gap measures what tables and figures add. Per-question results are in
`results/results.json`; reproduce them with
`python -m scripts.run_evaluation`.

![Recall at k](figures/recall_at_k.png)

Recall rises from 0.750 at k=1 to 1.000 at k=5, while the text-only
baseline stays at 0.000 until k=3 and reaches only 0.167 at k=5. The
gain is not from retrieving more items; it is from having the right
items in the index at all.

![Performance by evidence kind](figures/per_modality.png)

| Gold evidence kind | n | Recall@3 | Answer hit | Citation precision | Text-only recall@3 |
|---|---|---|---|---|---|
| Table | 6 | 1.000 | 1.000 | 0.389 | 0.000 |
| Figure | 3 | 1.000 | 1.000 | 0.333 | 0.000 |
| Text | 3 | 0.333 | 0.333 | 0.000 | 0.333 |

## Discussion and error analysis

**Table and figure questions are perfect.** All 6 table questions and
all 3 figure questions have their gold evidence ranked 1st. The whole
failure mode is in plain text: the 2 missed questions are the only text
questions that fail, and the third text question is retrieved but scores
zero citation precision.

**The two misses rank just outside the top 3.** "What are the four
categories in JudgeBench?" has its gold paragraph (p. 3: "350 response
pairs across four categories: general knowledge, reasoning, mathematics,
and...") ranked 4th. The top hit is a p. 6 paragraph about the three
categories of *judges*, which shares the words "categories" and "JudgeBench"
but answers a different question. "How does GPT-4o perform on JudgeBench
compared to random guessing?" has its gold paragraph (the abstract, p. 1)
ranked 5th; the top hits are p. 8-9 paragraphs that discuss GPT-4o numbers
in detail but never make the random-guessing comparison. At k=5 recall
reaches 1.000, so both gold paragraphs are close, but lexical matching
cannot tell that a one-line comparison in the abstract is the answer.
This is the expected limit of TF-IDF plus BM25 with no semantic
embeddings.

**Citation precision 0.278 has three causes, and only one is retrieval.**
First, the ceiling is 0.333: each question has one gold citation and
three citations are returned, so no question can score above 1/3. Second,
text citations are malformed: a text item's reference is already "p. 3",
and the answer code appends ", p. 3", emitting "[p. 3, p. 3]", which
never matches the gold "[p. 3]". All three text questions score 0.000
citation precision even when the gold paragraph is retrieved; the "How
many response pairs" question retrieves its gold paragraph at rank 3
and still scores 0. Third, table caption matching is by page order, so a
page with several tables can attach the wrong table number: the items
table-2 and table-6 carry the references "Table 1" and "Table 5" of the
other table on the same page, and the gold citations in `data/qa.json`
were written from those extracted references, so the mislabel is baked
into the gold labels. It also inflates two scores: the GPT-4o and
Prometheus2-7b questions reach 0.500 precision only because two
retrieved items share one "[Table 1, p. 7]" citation and collapse to a
single entry in the citation set. Citation precision therefore understates
retrieval quality and overstates it in two places at once; the honest
summary is that retrieval is strong and citation formatting is buggy.
Fixing the text citation format is the first item in Future work.

**Precision falls as k grows, as it should.** Citation precision is
0.750 at k=1, 0.417 at k=2, 0.278 at k=3 and 0.174 at k=5, because each
question has one gold citation and returning more items dilutes it. At
k=1 the ceiling is 1.0, and 9 of 12 questions already have their gold
citation first; the 3 that do not are the text questions, for the
formatting reason above.

## Limitations

- Figures are represented by caption plus surrounding text, not by
  pixels. The agent cites the figure and quotes what the paper says
  about it, but it cannot read a chart's bars or a plot's axes. A
  vision-language model would be needed for that.
- Table caption matching is by page order, so a page with several tables
  can attach the wrong table number. The evidence id is always correct;
  the displayed table number can be off.
- The QA set is small (12 questions, one paper). The numbers show the
  approach works on this paper, not that it generalises to every paper.
  Text questions are only 3 of 12, so the weak text result rests on very
  little data.
- Retrieval is lexical (TF-IDF plus BM25). It has no semantic embeddings,
  so a question phrased very differently from the paper may miss, as the
  two failed questions show.
- The installed PyMuPDF on the machine used for these runs reports
  version 2.2, while `requirements.txt` pins 1.26.3. A fresh install from
  the pins may parse tables slightly differently; re-run the evaluation
  after installing to confirm the numbers.

## Future work

- Fix the text citation format so a text citation reads "[p. 3]" instead
  of "[p. 3, p. 3]"; this alone should lift citation precision, since
  the gold paragraphs are already being retrieved.
- Match table captions by vertical distance to the table instead of page
  order, and rewrite the gold citations in `data/qa.json` from the paper
  rather than from the extracted references.
- Add a semantic ranker (embeddings) as a third signal in the fusion, to
  test whether the two failed text questions are fixed without hurting
  the perfect table and figure ranking.
- Add an optional vision-language figure describer for papers whose
  figures are raster images, keeping the caption route as the offline
  default.
- Grow the QA set to more papers and more text questions, so the text
  result is measured on more than 3 questions.

## Reproducibility

- Retrieval is deterministic: TF-IDF, BM25 and reciprocal rank fusion
  use no randomness, so no seed is needed and the same input gives the
  same output.
- Versions used for the reported runs: Python 3.12.3, scikit-learn
  1.9.1, numpy 1.26.4, PyMuPDF 2.2 installed (pinned 1.26.3, see the
  limitation above), matplotlib 3.6.3 for the figures.
- Hardware: 4 vCPU, 8 GB RAM, no GPU. Ingestion and evaluation each run
  in seconds. No API key and no network access are needed at run time.
- To reproduce every number: `pip install -r requirements.txt`, then
  `python -m scripts.ingest`, `python -m scripts.run_evaluation`, and
  `python -m scripts.plot_results` (with `requirements-dev.txt`
  installed for the plots).

## Structure

- `src/ingest.py` - PDF parsing: text paragraphs, tables (markdown),
  figures (caption plus context)
- `src/retrieve.py` - hybrid TF-IDF plus BM25 retrieval with reciprocal
  rank fusion and modality routing
- `src/answer.py` - extractive answering with citations
- `src/evaluate.py` - QA evaluation against the text-only baseline
- `scripts/ingest.py`, `scripts/ask.py`, `scripts/run_evaluation.py`,
  `scripts/plot_results.py` - CLIs; the plot script regenerates the
  figures from real evaluation runs
- `figures/` - architecture diagram and evaluation plots
- `data/judgebench.pdf` - the paper used for the evaluation (Tan et al.
  2024, ICLR 2025)
- `data/qa.json` - 12 hand-written questions with gold evidence and
  expected values

## Related work

UniDoc-Bench (Peng et al. 2025) is a large benchmark for document
centric multimodal RAG. Its experiments show that neither text nor
images alone are enough for document QA, and that current multimodal
embeddings remain inadequate. MultiFinRAG (Gondhalekar et al. 2025)
targets financial QA and shows that treating tables as plain text
destroys numerical context; it uses a multimodal LLM to summarise tables
and figures into structured text before embedding. Sauca and Rusnac
(2026) build a multimodal hybrid RAG system for scientific documents
that uses Qwen2-VL-2B-Instruct to describe tables and figures, combines
semantic and lexical search with reciprocal rank fusion, and reranks with
a cross-encoder.

The gap this project addresses is cost and transparency: the systems
above need a vision-language model, embeddings, or both. This project
keeps tables as structured markdown, represents each figure by its
caption plus the paragraph that discusses it, and retrieves with a
transparent lexical hybrid plus explicit modality routing. The result
above shows that, on this paper, the light route retrieves every table
and figure question at rank 1 and beats the text-only baseline by about
10x on recall@3, while its weaknesses (plain-text ranking, citation
formatting, no pixel-level figure reading) are exactly the places where
the heavier systems spend their budget.

## References

- Tan, Sijun, Siyuan Zhuang, Kyle Montgomery, William Y. Tang,
  Alejandro Cuadron, Chenguang Wang, Raluca Ada Popa, and Ion Stoica.
  2024. JudgeBench: A Benchmark for Evaluating LLM-Based Judges.
  ICLR 2025. arXiv:2410.12784. https://arxiv.org/abs/2410.12784
- Peng, Xiangyu, Can Qin, Zeyuan Chen, Ran Xu, Caiming Xiong, and
  Chien-Sheng Wu. 2025. UniDoc-Bench: A Unified Benchmark for
  Document-Centric Multimodal RAG. arXiv:2510.03663.
  https://arxiv.org/abs/2510.03663
- Gondhalekar, Chinmay, Urjitkumar Patel, and Fang-Chun Yeh. 2025.
  MultiFinRAG: An Optimized Multimodal Retrieval-Augmented Generation
  (RAG) Framework for Financial Question Answering. arXiv:2506.20821.
  https://arxiv.org/abs/2506.20821
- Sauca, Alexandru-Andrei, and Ana-Luiza Rusnac. 2026. Multimodal
  Hybrid Retrieval-Augmented Generation for Scientific Document
  Understanding using Open-Source SLMs. arXiv:2607.24799.
  https://arxiv.org/abs/2607.24799
