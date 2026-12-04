# Multimodal Document Agent

Ask questions about a research paper and get answers that cite the exact
table or figure the answer came from. The agent ingests a PDF, extracts
text paragraphs, tables, and figures into one evidence index, retrieves
the most relevant evidence with hybrid search, and answers extractively
with citations.

## Research gap

Most RAG pipelines flatten a paper into plain text. Tables lose their
structure and figures lose their meaning, so questions about a number in
a table or a result in a figure get a wrong or uncited answer. Recent
work confirms this: UniDoc-Bench (Peng et al. 2025) shows that neither
text nor images alone are enough for document QA, and that current
multimodal embeddings are still inadequate; MultiFinRAG (Gondhalekar et
al. 2025) shows that treating tables as plain text destroys the numerical
context. Those systems rely on a vision-language model to describe
figures. This project takes a different, lighter route: it keeps tables
as structured markdown, represents each figure by its caption plus the
paragraph that discusses it, and uses a transparent hybrid retriever
(TF-IDF plus BM25, fused by reciprocal rank fusion) with explicit
modality routing. No vision model and no API key are needed, so the whole
agent runs offline on a laptop.

## Results (JudgeBench paper, 27 pages, 12 hand-written questions)

| Metric | Multimodal agent | Text-only baseline |
|---|---|---|
| Recall@3 | 0.833 | 0.083 |
| Answer hit rate | 0.833 | - |
| Citation precision | 0.278 | - |

Recall@3 is the fraction of questions whose gold evidence (a table, a
figure, or a paragraph) is in the top 3 retrieved items. The text-only
baseline uses the same retriever on text paragraphs alone. The multimodal
agent answers 10 of 12 questions; the two misses are text questions
whose gold paragraph ranks 4th. Citation precision is capped at 0.33
here because each question has one gold citation and three citations are
returned. Run `python -m scripts.run_evaluation` to reproduce these
numbers.

## How to run

```bash
pip install -r requirements.txt
python -m scripts.ingest --pdf data/judgebench.pdf --out data/evidence.jsonl
python -m scripts.ask --evidence data/evidence.jsonl --question "What is the overall accuracy of GPT-4o on JudgeBench?"
python -m scripts.run_evaluation
```

## Structure

- `src/ingest.py` - PDF parsing: text paragraphs, tables (markdown), figures (caption plus context)
- `src/retrieve.py` - hybrid TF-IDF plus BM25 retrieval with reciprocal rank fusion and modality routing
- `src/answer.py` - extractive answering with citations
- `src/evaluate.py` - QA evaluation against the text-only baseline
- `scripts/ingest.py`, `scripts/ask.py`, `scripts/run_evaluation.py` - CLIs
- `data/judgebench.pdf` - the paper used for the evaluation (Tan et al. 2024, ICLR 2025)
- `data/qa.json` - 12 hand-written questions with gold evidence and expected values

## Limitations

- Figures are represented by caption plus surrounding text, not by pixels.
  The agent cites the figure and quotes what the paper says about it, but
  it cannot read a chart's bars or a plot's axes. A vision-language model
  would be needed for that.
- Table caption matching is by page order, so a page with several tables
  can attach the wrong table number. The evidence id is always correct;
  the displayed table number can be off.
- The QA set is small (12 questions, one paper). The numbers show the
  approach works on this paper, not that it generalises to every paper.
- Retrieval is lexical (TF-IDF plus BM25). It has no semantic embeddings,
  so a question phrased very differently from the paper may miss.

## Sources

- Tan et al. 2024, "JudgeBench: A Benchmark for Evaluating LLM-Based Judges", arXiv:2410.12784, ICLR 2025
- Peng et al. 2025, "UniDoc-Bench: A Unified Benchmark for Document-Centric Multimodal RAG", arXiv:2510.03663
- Gondhalekar et al. 2025, "MultiFinRAG", arXiv:2506.20821
- Sauca et al. 2025, "Multimodal Hybrid RAG for Scientific Document Understanding", arXiv:2607.24799
