"""Run the QA evaluation and save results to results/results.json.

By default the semantic reranker (src/rerank.py) is used: the headline
metrics are the reranked run and the lexical-only run is kept alongside
under the lexical_ keys. Pass --no-rerank to reproduce the lexical-only
run. The reranker downloads its ONNX model (about 87 MB) on first use
and caches it in the Hugging Face cache; no network is needed after that.

Usage:
    python -m scripts.run_evaluation [--evidence ...] [--qa ...]
        [--k 3] [--out results/results.json] [--no-rerank]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluate import evaluate, load_qa
from src.ingest import load_evidence


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", default="data/evidence.jsonl")
    ap.add_argument("--qa", default="data/qa.json")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--out", default="results/results.json")
    ap.add_argument("--no-rerank", action="store_true",
                    help="skip the semantic reranker (lexical only)")
    args = ap.parse_args()
    evidence = load_evidence(args.evidence)
    qa = load_qa(args.qa)
    reranker = None
    load_seconds = 0.0
    if not args.no_rerank:
        from src.rerank import SemanticRanker

        reranker = SemanticRanker()
        t0 = time.time()
        try:
            reranker._load()
        except Exception as exc:  # noqa: BLE001 - fall back, do not fail
            print(f"Reranker unavailable ({exc}); running lexical only.")
            reranker = None
        load_seconds = time.time() - t0
    t0 = time.time()
    results = evaluate(evidence, qa, k=args.k, reranker=reranker)
    results["eval_seconds"] = round(time.time() - t0, 1)
    results["reranker_load_seconds"] = round(load_seconds, 1)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    mode = "reranked" if reranker is not None else "lexical"
    print(f"n={results['n']} mode={mode} recall@{args.k}="
          f"{results['recall@%d' % args.k]:.3f} "
          f"citation_precision={results['citation_precision']:.3f} "
          f"answer_hit={results['answer_hit']:.3f} "
          f"text_only_recall={results['text_only_recall@%d' % args.k]:.3f}")
    if reranker is not None:
        print(f"lexical recall@{args.k}="
              f"{results['lexical_recall@%d' % args.k]:.3f} "
              f"eval_seconds={results['eval_seconds']} "
              f"reranker_load_seconds={results['reranker_load_seconds']}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
