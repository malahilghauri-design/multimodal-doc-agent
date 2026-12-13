# Reproducibility

## Measured study scope

One document, the JudgeBench paper (Tan et al. 2024, arXiv:2410.12784,
27 pages, data/judgebench.pdf), 12 hand-written questions with gold
evidence and gold citations (data/qa.json), k = 3. Conditions B0, B1
and P1 are defined in the README conditions table. The same 12
questions are paired across all conditions.

## Entry points

| Step | Command | Output |
|---|---|---|
| Ingest | python -m scripts.ingest --pdf data/judgebench.pdf --out data/evidence.jsonl | data/evidence.jsonl, 347 items |
| B1 lexical evaluation | python -m scripts.run_evaluation --no-rerank | results/results.json lexical fields |
| P1 reranked evaluation | python -m scripts.run_evaluation | results/results.json |
| Ablation | python -m scripts.ablation --rerank | results/ablation.json |
| Headline table and statistics | python -m scripts.make_headline_table | results/headline.csv |
| Figures | python -m scripts.plot_results | figures/recall_at_k.png, figures/per_modality.png |
| Tests | python -m pytest tests/ -q | test report |

## Seeds, versions, hardware

Retrieval and reranking are deterministic, so no seed affects the
scores. Bootstrap intervals use seed 42 and 10,000 resamples.
Versions: Python 3.12.3, PyMuPDF 2.2, scikit-learn 1.9.1, numpy
1.26.4, onnxruntime 1.32.0, tokenizers 0.23.3, huggingface_hub 2.6.0,
pinned in requirements.txt. Reranker model:
cross-encoder/ms-marco-MiniLM-L-6-v2, ONNX on CPU, about 87 MB,
downloaded once and cached. Hardware for the 12 Dec 2026 re-runs:
CPU-only VM, no GPU.

## Measured cost

On 12 Dec 2026 the B1 lexical evaluation finished in about 4.5
seconds wall time including startup. The P1 reranked evaluation took
111.8 seconds of evaluation time plus 4.2 seconds of model load,
recorded in results/results.json as eval_seconds and
reranker_load_seconds. No API cost: everything runs offline after
the one-off model download.

## Data licence

The JudgeBench paper PDF is included for evaluation only; cite Tan
et al. 2024 (arXiv:2410.12784) for the paper itself. Code is MIT
licensed, see LICENSE.
