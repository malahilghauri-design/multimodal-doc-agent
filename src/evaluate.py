"""Evaluate retrieval and answering on a hand-written QA set.

Metrics:
- recall@k: fraction of questions whose gold evidence id is in the top-k.
- citation precision: fraction of returned citations that are gold.
- answer hit: fraction of answers whose text contains the expected value.

A text-only baseline (same retriever, text evidence only) is run for
comparison, so the gain from tables and figures is measured, not assumed.
"""
import json

from .answer import answer
from .retrieve import Retriever


def load_qa(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def evaluate(evidence, qa, k=3):
    retriever = Retriever(evidence)
    text_only = Retriever([e for e in evidence if e.kind == "text"])
    rows = []
    for q in qa:
        hits = retriever.retrieve(q["question"], k=k)
        hit_ids = [ev.id for ev, _, _ in hits]
        gold = q["gold_evidence"]
        recall = 1.0 if gold in hit_ids else 0.0
        gold_cits = set(q["gold_citations"])
        got_cits = set()
        for ev, _, _ in hits:
            got_cits.add(f"[{ev.ref}, p. {ev.page}]")
        prec = (
            len(gold_cits & got_cits) / len(got_cits) if got_cits else 0.0
        )
        ans = answer(retriever, q["question"], k=k)
        hit = 1.0 if q["expected"] in ans["answer"] else 0.0
        hits_text = text_only.retrieve(q["question"], k=k)
        recall_text = 1.0 if gold in [ev.id for ev, _, _ in hits_text] else 0.0
        rows.append(
            {
                "question": q["question"],
                "recall@%d" % k: recall,
                "citation_precision": round(prec, 3),
                "answer_hit": hit,
                "text_only_recall@%d" % k: recall_text,
            }
        )
    n = len(rows)
    return {
        "n": n,
        "recall@%d" % k: sum(r["recall@%d" % k] for r in rows) / n,
        "citation_precision": sum(r["citation_precision"] for r in rows) / n,
        "answer_hit": sum(r["answer_hit"] for r in rows) / n,
        "text_only_recall@%d" % k: sum(r["text_only_recall@%d" % k] for r in rows)
        / n,
        "rows": rows,
    }
