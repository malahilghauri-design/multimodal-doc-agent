"""Ask the document agent a question.

Usage:
    python -m scripts.ask --evidence data/evidence.jsonl --question "What is GPT-4o accuracy on JudgeBench?"
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.answer import answer
from src.ingest import load_evidence
from src.retrieve import Retriever


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", default="data/evidence.jsonl")
    ap.add_argument("--question", required=True)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    evidence = load_evidence(args.evidence)
    retriever = Retriever(evidence)
    result = answer(retriever, args.question, k=args.k)
    print(result["answer"])
    print()
    print("Citations:", ", ".join(result["citations"]) or "none")


if __name__ == "__main__":
    main()
