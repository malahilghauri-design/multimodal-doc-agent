# Multimodal Document Agent

Ask questions about a research paper and get answers that cite the exact
table or figure they came from. No vision model, no API key, no internet:
the whole agent runs offline on a laptop.

**Results on the JudgeBench paper (27 pages, 12 hand-written questions):
recall@3 1.000 and answer hit rate 1.000 after semantic reranking
(lexical only: recall@3 0.833, answer hit 0.833). The text-only baseline
scores recall@3 0.083, so keeping tables and figures in the index gives
about 12x the recall. Citation precision is 0.347: 11 of the 12 questions
score the 0.333 ceiling for this setup (one gold citation among three
returned), and one scores 0.500 only because two returned text items
share the page citation "[p. 8]" (see the error analysis). Every number
below carries a 95 percent confidence interval from a percentile
bootstrap over questions (10,000 resamples, seed 42). With 12 questions
the intervals are wide; the reranked recall interval is [1.000, 1.000]
only because all 12 questions are correct, which is not proof the
method generalises.**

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
title, column headers and row labels, not the full numeric grid. The
top 10 lexical hits are then re-ordered by a semantic reranker, a
cross-encoder (cross-encoder/ms-marco-MiniLM-L-6-v2, ONNX on CPU), and
the top 3 are kept. The reranker scores each candidate twice, once as a
whole passage and once by its best single sentence, and blends the
better of the two with the lexical score. It is what fixes the two
plain-text misses; a bi-encoder reranker was tried first and made
things worse (see the error analysis). The reranker needs a one-off
model download of about 87 MB and is optional:
`python -m scripts.run_evaluation --no-rerank` reproduces the
lexical-only numbers.

Answering is extractive only. The top 3 evidence items are quoted with
a citation such as `[Table 1, p. 7]` or `[Figure 2, p. 4]`. For a table,
the row naming the queried model is quoted so the exact numbers appear.
For a text paragraph, the sentence sharing the most words with the
question is quoted, not always the first 300 characters: in a long
paragraph the answer can sit after the cut point. If no evidence passes
the relevance threshold (TF-IDF cosine below
0.05), the agent says it could not find evidence instead of guessing.
Full detail is in [ARCHITECTURE.md](ARCHITECTURE.md).

## Results

12 hand-written questions with a gold evidence id, gold citations and an
expected value each (`data/qa.json`). Recall@k is the fraction of
questions whose gold evidence is in the top k. Answer hit is the
fraction of answers containing the expected value. Citation precision is
the fraction of returned citations that are gold. Intervals are 95
percent percentile bootstrap intervals over questions (10,000 resamples,
seed 42); the reranked recall and answer-hit intervals are [1.000, 1.000]
because all 12 questions are correct.

| Metric (k = 3) | Multimodal agent + reranker | Lexical only | Text-only baseline |
|---|---|---|---|
| Recall@3 | 1.000 [1.000, 1.000] | 0.833 [0.583, 1.000] | 0.083 [0.000, 0.250] |
| Answer hit rate | 1.000 [1.000, 1.000] | 0.833 [0.583, 1.000] | - |
| Citation precision | 0.347 [0.333, 0.375] | 0.278 [0.194, 0.333] | - |

The baseline uses the same retriever on text paragraphs alone, so the
gap measures what tables and figures add. Per-question results, gold
ranks, and both runs are in `results/results.json`; reproduce them with
`python -m scripts.run_evaluation` (add `--no-rerank` for the lexical
run only).

![Recall at k](figures/recall_at_k.png)

Recall rises from 0.750 at k=1 to 0.833 at k=2 and reaches 1.000 at k=3,
while the text-only baseline stays at 0.000 until k=3 and reaches only
0.167 at k=5. The gain is not from retrieving more items; it is from
having the right items in the index at all, plus the reranker putting
the two missed text paragraphs into the top 3.

![Performance by evidence kind](figures/per_modality.png)

| Gold evidence kind | n | Recall@3 | Answer hit | Citation precision | Text-only recall@3 |
|---|---|---|---|---|---|
| Table | 6 | 1.000 | 1.000 | 0.361 | 0.000 |
| Figure | 3 | 1.000 | 1.000 | 0.333 | 0.000 |
| Text | 3 | 1.000 | 1.000 | 0.333 | 0.333 |

Text recall@3 went from 0.333 (lexical only) to 1.000 with the reranker.
Table precision is 0.361 rather than 0.333 because one table question
scores 0.500: two of its returned text items share the page citation
"[p. 8]", so only two distinct citations are returned and the gold one
is half of them.

## Fusion and RRF ablation

One setting changed at a time from the shipped default (RRF k=60,
specific reference boost 3x, modality boost 1.5x, value boost 1.5x),
same 12 questions at k=3, no reranker except the last row. Full rows in
`results/ablation.json`; reproduce with `python -m scripts.ablation`
(add `--rerank` for the last row).

| Setting | Recall@3 | Citation precision | Answer hit |
|---|---|---|---|
| TF-IDF only | 0.750 | 0.250 | 0.750 |
| BM25 only | 0.917 | 0.319 | 0.917 |
| RRF, no boosts | 0.417 | 0.139 | 0.417 |
| RRF default (k=60, boosts on) | 0.833 | 0.278 | 0.833 |
| RRF k=10 | 0.917 | 0.306 | 0.917 |
| RRF k=30 | 0.833 | 0.278 | 0.833 |
| RRF k=100 | 0.833 | 0.278 | 0.833 |
| Specific reference boost 1x | 0.583 | 0.194 | 0.583 |
| Specific reference boost 5x | 0.833 | 0.278 | 0.833 |
| Modality boost 1x | 0.833 | 0.278 | 0.833 |
| Value boost 1x | 0.667 | 0.222 | 0.667 |
| RRF default + reranker | 1.000 | 0.347 | 1.000 |

What the table shows: the boosts do real work (no boosts drops recall
to 0.417, and the specific-reference and value boosts each cost a
question when removed), while the modality boost alone changes nothing
on this set. Two settings each beat the default by one question (BM25
only and RRF k=10, both 0.917), which is within noise on 12 questions,
so the default was kept; the reranker on top of the default reaches
1.000, and it also reaches 1.000 on top of RRF k=10, so the reranked
result does not depend on that choice.

## Discussion and error analysis

**Table and figure questions are perfect, and the text questions are
now fixed too.** All 6 table questions and all 3 figure questions have
their gold evidence ranked 1st, and the 3 text questions are ranked 1st,
2nd and 3rd. The two text questions that the lexical pipeline missed
now rank 3rd each after reranking, and no table or figure question
dropped out of the top 3.

**Why the lexical pipeline missed them.** "What are the four
categories in JudgeBench?" has its gold paragraph (p. 3: "350 response
pairs across four categories: general knowledge, reasoning, mathematics,
and...") ranked 4th lexically. The top hit is a p. 6 paragraph about the three
categories of *judges*, which shares the words "categories" and "JudgeBench"
but answers a different question. "How does GPT-4o perform on JudgeBench
compared to random guessing?" has its gold paragraph (the abstract, p. 1)
ranked 5th lexically; the top hits are p. 8-9 paragraphs that discuss GPT-4o numbers
in detail but never make the random-guessing comparison. The lexical
scores are bunched within 0.003 of each other, so the failure is ranking,
not missing evidence.

**The reranker that fixed them, and the one that did not.** A bi-encoder
reranker (all-MiniLM-L6-v2, whole-passage cosine) was tried first and made
recall@3 worse: 0.417 on its own and 0.750 blended with the lexical score,
because a short question against a long paragraph dilutes the match. The
cross-encoder (cross-encoder/ms-marco-MiniLM-L-6-v2, ONNX on CPU) scores
each question-passage pair jointly. Passage-level cross-encoder scores
alone give recall@3 0.833 and fix only the "four categories" question;
sentence-level scores alone also give 0.833 and fix only the
"random guessing" question. The shipped blend, 0.5 times the normalised
lexical score plus 0.5 times the larger of the normalised passage and
sentence scores, gives 1.000. Two cautions: the blend and its 0.5 weight
were chosen on the same 12 questions they are measured on, so they need
a held-out question set before they can be called general; and the
reranker costs a one-off download of about 87 MB plus about 2 minutes
for a full 12-question evaluation on this VM, against seconds for the
lexical pipeline.

**Fixing retrieval was not enough for the answers.** When the two gold
paragraphs first entered the top 3, answer hit stayed at 0.833: the
answers quote the first 300 characters, and both expected values sit
after the cut point ("four categories" is about 300 characters into its
paragraph, "slightly better than random guessing" is at the end of the
abstract). Text answers now quote the sentence sharing the most words
with the question instead, which brings answer hit to 1.000 without
changing any table or figure answer.

**Citation precision 0.347 is a ceiling effect, not a retrieval
problem.** Each question has one gold citation and three citations are
returned, so no question can score above 1/3 unless returned citations
collapse. Eleven of the twelve questions score exactly 0.333: their gold
citation is among the three returned. The twelfth, the Skywork reward
model question, scores 0.500 only because two of its returned text items
share the page citation "[p. 8]", so two distinct citations are returned
and the gold one is half of them. Citation precision therefore tracks
retrieval here, and it understates nothing: the number is 11/12 at the
ceiling and 1/12 at 0.500 for a shared citation.

Two citation bugs were found and fixed in a 6 Dec 2026 audit, and the
numbers above are from a fresh evaluation run after the fix. First,
text citations were malformed: a text item's reference is already
"p. 3", and the answer code appended ", p. 3", emitting "[p. 3, p. 3]",
which never matched the gold "[p. 3]". The "How many response pairs"
question retrieved its gold paragraph at rank 3 and still scored
0.000. Citations are now formatted in one place (`format_citation` in
`src/answer.py`, used by both answering and evaluation): text items
cite as "[p. 3]", tables and figures as "[Table 1, p. 7]". Second,
table captions were matched to the closest caption *above* each table,
but in this paper the caption sits just below its table. The items
table-2 and table-6 took the number of the table above them ("Table 1"
and "Table 5"); they are really Table 2 (p. 7, Arena-Hard judge with
different underlying models) and Table 6 (p. 18, inconsistency rates),
checked against the paper. Caption matching now takes the nearest
caption above or below the table by vertical gap, the gold citation
for the o3-mini question was corrected from "[Table 1, p. 7]" to
"[Table 2, p. 7]", and `data/evidence.jsonl` was regenerated. The fix
also removed a score inflation: the GPT-4o and Prometheus2-7b
questions used to score 0.500 only because two retrieved items shared
one "[Table 1, p. 7]" citation and collapsed to a single entry in the
citation set; they now score 0.333 like every other retrieved
question. The headline precision is unchanged at 0.278, but its
composition is now clean: 10 questions at the 0.333 ceiling, 2 at
zero for genuine retrieval misses.

**Precision falls as k grows, as it should.** For the lexical run,
citation precision is 0.750 at k=1, 0.375 at k=2, 0.278 at k=3 and
0.215 at k=5, because each question has one gold citation and returning
more items dilutes it. At k=1 the ceiling is 1.0, and 9 of 12 questions
already have their gold citation first; the 3 that do not are the two
missed text questions and the "How many response pairs" question, whose
gold paragraph is ranked 3rd.

## Limitations

- Figures are represented by caption plus surrounding text, not by
  pixels. The agent cites the figure and quotes what the paper says
  about it, but it cannot read a chart's bars or a plot's axes. A
  vision-language model would be needed for that.
- Table caption matching takes the nearest caption above or below each
  table by vertical gap. That is right for this paper, where captions
  sit just below their tables, but a caption search also matches
  in-text mentions of tables ("see Table 1"), so on a page with
  several tables and many mentions the nearest match could be a
  mention rather than a caption. The evidence id is always correct;
  the displayed table number can be off on other papers.
- The QA set is small (12 questions, one paper). The numbers show the
  approach works on this paper, not that it generalises to every paper.
  Text questions are only 3 of 12, so the weak text result rests on very
  little data. The reranked recall@3 of 1.000 has a bootstrap interval of
  [1.000, 1.000] only because all 12 questions are correct; one new
  question could move it. The reranker blend and its 0.5 weight were
  chosen on the same 12 questions they are measured on.
- Retrieval is lexical (TF-IDF plus BM25) before reranking. The reranker
  fixes the two failed questions on this set, but it only re-orders the
  top 10 lexical hits: a gold paragraph ranked below 10th lexically
  could never be rescued.
- The reranker costs a one-off model download of about 87 MB and about
  2 minutes for a 12-question evaluation on this VM (131.5 s measured,
  including a 23.4 s model load), against seconds for the lexical
  pipeline. The lexical pipeline still runs without it
  (`--no-rerank`).
- Versions matter for table detection: `requirements.txt` pins
  PyMuPDF 2.2, which finds all 8 tables in this paper. The older pin
  (1.26.3) found only 3 tables with the default detection, so a fresh
  install from the old pin did not reproduce the shipped evidence.
  Ingestion is deterministic for a fixed PyMuPDF version; re-run the
  evaluation after upgrading it.

## Future work

- Grow the QA set to more papers and more text questions, so the text
  result is measured on more than 3 questions, and re-check the reranker
  blend on a held-out set before trusting the 1.000.
- Add an optional vision-language figure describer for papers whose
  figures are raster images, keeping the caption route as the offline
  default.
- Grow the QA set to more papers and more text questions, so the text
  result is measured on more than 3 questions.

Done in the 6 Dec 2026 audit: the text citation format now reads
"[p. 3]" instead of "[p. 3, p. 3]", table captions are matched by
nearest vertical distance instead of page order, and the gold citation
for the o3-mini question was corrected to "[Table 2, p. 7]". The
headline citation precision stayed at 0.278 after a fresh evaluation
run, with the per-question composition cleaned up (see the error
analysis above).

Done 9 Dec 2026: confidence intervals added to every reported metric
(percentile bootstrap, 10,000 resamples, seed 42); the two missed text
questions fixed with a cross-encoder reranker (recall@3 0.833 to 1.000,
answer hit 0.833 to 1.000, with the bi-encoder negative result recorded);
text answers now quote the best-matching sentence instead of the first
300 characters; and the fusion/RRF ablation added
(`results/ablation.json`, table above). The reranker blend was chosen on
the same 12 questions it is measured on, so it needs a held-out set
before it can be called general.

## Reproducibility

- Retrieval is deterministic: TF-IDF, BM25 and reciprocal rank fusion
  use no randomness, so no seed is needed and the same input gives the
  same output. The reranker is deterministic too (ONNX inference, no
  sampling). The bootstrap intervals use seed 42 and 10,000 resamples.
- Versions used for the reported runs: Python 3.12.3, scikit-learn
  1.9.1, numpy 1.26.4, PyMuPDF 2.2 (pinned in `requirements.txt`;
  the older 1.26.3 pin found only 3 of the 8 tables), matplotlib
  3.8.4 for the figures, onnxruntime 1.32.0, tokenizers 0.23.3,
  huggingface_hub 2.6.0 for the reranker. Reranker model:
  cross-encoder/ms-marco-MiniLM-L-6-v2, ONNX file (about 87 MB),
  downloaded once from Hugging Face and cached; no network is needed
  after that, and no API key is needed at run time.
- Hardware: 4 vCPU, 8 GB RAM, no GPU. The lexical evaluation runs in
  seconds. The reranked evaluation took 131.5 s on this VM, including
  a 23.4 s model load.
- To reproduce every number: `pip install -r requirements.txt`, then
  `python -m scripts.ingest`, `python -m scripts.run_evaluation`, and
  `python -m scripts.plot_results` (with `requirements-dev.txt`
  installed for the plots). Add `--no-rerank` to `run_evaluation` for
  the lexical-only numbers, and run `python -m scripts.ablation
  --rerank` for the ablation table.

## Structure

- `src/ingest.py` - PDF parsing: text paragraphs, tables (markdown),
  figures (caption plus context)
- `src/retrieve.py` - hybrid TF-IDF plus BM25 retrieval with reciprocal
  rank fusion and modality routing
- `src/rerank.py` - cross-encoder reranking of the top 10 lexical hits
- `src/answer.py` - extractive answering with citations
- `src/evaluate.py` - QA evaluation against the text-only baseline,
  with bootstrap confidence intervals
- `scripts/ingest.py`, `scripts/ask.py`, `scripts/run_evaluation.py`,
  `scripts/ablation.py`, `scripts/plot_results.py` - CLIs; the plot
  script regenerates the figures from real evaluation runs, and the
  ablation script runs the fusion and RRF ablation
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
