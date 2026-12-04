"""Run the QA evaluation and save results to results/results.json.

Usage:
    python -m scripts.run_evaluation --evidence data/evidence.jsonl --qa data/qa.json
"""
import argparse
import json
import sys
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
    args = ap.parse_args()
    evidence = load_evidence(args.evidence)
    qa = load_qa(args.qa)
    results = evaluate(evidence, qa, k=args.k)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"n={results['n']} recall@{args.k}={results['recall@%d' % args.k]:.3f} "
          f"citation_precision={results['citation_precision']:.3f} "
          f"answer_hit={results['answer_hit']:.3f} "
          f"text_only_recall={results['text_only_recall@%d' % args.k]:.3f}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
