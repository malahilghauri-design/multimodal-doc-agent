# Data

- `judgebench.pdf`: Tan et al. 2024, "JudgeBench: A Benchmark for
  Evaluating LLM-Based Judges", arXiv:2410.12784, ICLR 2025. 27 pages.
  Downloaded from https://arxiv.org/pdf/2410.12784.
- `evidence.jsonl`: the parsed evidence (text paragraphs, tables,
  figures) produced by `python -m scripts.ingest`.
- `qa.json`: 12 hand-written questions about this paper, each with a
  gold evidence id, gold citations, and an expected value. Written by
  reading the paper's tables and text; the expected values are quoted
  from the paper.
