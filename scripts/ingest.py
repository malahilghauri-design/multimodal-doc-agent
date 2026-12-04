"""Ingest a PDF into evidence items.

Usage:
    python -m scripts.ingest --pdf data/judgebench.pdf --out data/evidence.jsonl
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingest import ingest_pdf, save_evidence


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out", default="data/evidence.jsonl")
    args = ap.parse_args()
    evidence = ingest_pdf(args.pdf)
    save_evidence(evidence, args.out)
    kinds = {}
    for e in evidence:
        kinds[e.kind] = kinds.get(e.kind, 0) + 1
    print(f"Ingested {len(evidence)} evidence items: {kinds}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
