"""Fusion and RRF ablation.

Runs the QA evaluation under one-at-a-time changes to the retrieval
settings, on the same 12 questions at k=3, and writes the table to
results/ablation.json. No setting is claimed to be best until this
table exists.

Usage:
    python -m scripts.ablation [--rerank]

With --rerank, one extra row reranks the default setting with the
semantic reranker from src/rerank.py (needs the model download).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.answer import answer, format_citation
from src.evaluate import load_qa
from src.ingest import load_evidence
from src.retrieve import Retriever

ROOT = Path(__file__).resolve().parent.parent

CONFIGS = [
    ("tfidf_only", {"use_bm25": False}),
    ("bm25_only", {"use_tfidf": False}),
    ("rrf_no_boosts", {"specific_boost": 1.0, "modality_boost": 1.0,
                        "value_boost": 1.0}),
    ("rrf_default", {}),
    ("rrf_k10", {"rrf_k": 10}),
    ("rrf_k30", {"rrf_k": 30}),
    ("rrf_k100", {"rrf_k": 100}),
    ("specific_1x", {"specific_boost": 1.0}),
    ("specific_5x", {"specific_boost": 5.0}),
    ("modality_1x", {"modality_boost": 1.0}),
    ("value_1x", {"value_boost": 1.0}),
]


def run_config(evidence, qa, k=3, reranker=None, **kwargs):
    retriever = Retriever(evidence, **kwargs)
    recalls, precs, hits = [], [], []
    for q in qa:
        got = retriever.retrieve(q["question"], k=k, reranker=reranker)
        ids = [ev.id for ev, _, _ in got]
        recalls.append(1.0 if q["gold_evidence"] in ids else 0.0)
        got_cits = {format_citation(ev) for ev, _, _ in got}
        gold_cits = set(q["gold_citations"])
        precs.append(len(gold_cits & got_cits) / len(got_cits) if got_cits else 0.0)
        ans = answer(retriever, q["question"], k=k, reranker=reranker)
        hits.append(1.0 if q["expected"] in ans["answer"] else 0.0)
    n = len(qa)
    return {
        "recall@3": round(sum(recalls) / n, 3),
        "citation_precision": round(sum(precs) / n, 3),
        "answer_hit": round(sum(hits) / n, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerank", action="store_true",
                    help="add a reranked row for the default setting")
    args = ap.parse_args()
    evidence = load_evidence(ROOT / "data" / "evidence.jsonl")
    qa = load_qa(ROOT / "data" / "qa.json")
    rows = []
    for name, kwargs in CONFIGS:
        res = run_config(evidence, qa, **kwargs)
        rows.append({"setting": name, "rrf_k": kwargs.get("rrf_k", 60),
                     "specific_boost": kwargs.get("specific_boost", 3.0),
                     "modality_boost": kwargs.get("modality_boost", 1.5),
                     "value_boost": kwargs.get("value_boost", 1.5),
                     "use_tfidf": kwargs.get("use_tfidf", True),
                     "use_bm25": kwargs.get("use_bm25", True), **res})
        print(f"{name:15s} recall@3={res['recall@3']:.3f} "
              f"precision={res['citation_precision']:.3f} "
              f"answer_hit={res['answer_hit']:.3f}")
    if args.rerank:
        from src.rerank import SemanticRanker

        reranker = SemanticRanker()
        res = run_config(evidence, qa, reranker=reranker)
        rows.append({"setting": "rrf_default+rerank", "rrf_k": 60,
                     "specific_boost": 3.0, "modality_boost": 1.5,
                     "value_boost": 1.5, "use_tfidf": True, "use_bm25": True,
                     **res})
        print(f"{'rrf_default+rerank':15s} recall@3={res['recall@3']:.3f} "
              f"precision={res['citation_precision']:.3f} "
              f"answer_hit={res['answer_hit']:.3f}")
    out = ROOT / "results" / "ablation.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"n": len(qa), "k": 3, "rows": rows}, f, indent=2)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
