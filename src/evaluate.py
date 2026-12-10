"""Evaluate retrieval and answering on a hand-written QA set.

Metrics:
- recall@k: fraction of questions whose gold evidence id is in the top-k.
- citation precision: fraction of returned citations that are gold.
- answer hit: fraction of answers whose text contains the expected value.

A text-only baseline (same retriever, text evidence only) is run for
comparison, so the gain from tables and figures is measured, not assumed.

Every reported mean carries a 95 percent confidence interval from a
percentile bootstrap over questions (10,000 resamples, seed 42). With
12 questions the intervals are wide; that width is part of the result.
If a reranker is passed, the headline metrics are the reranked run and
the lexical-only run is kept alongside it under the lexical_ keys, so
the before/after comparison is measured on the same questions.
"""
import json

import numpy as np

from .answer import answer, format_citation
from .retrieve import Retriever

N_BOOT = 10000
BOOT_SEED = 42


def load_qa(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def bootstrap_ci(values, n_boot=N_BOOT, seed=BOOT_SEED):
    """Percentile bootstrap 95 percent interval for the mean of values.

    Resamples the per-question scores with replacement, recomputes the
    mean each time, and returns the 2.5th and 97.5th percentiles. The
    seed is fixed, so the interval is reproducible."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _gold_rank(retriever, question, gold, reranker=None):
    """Rank of the gold evidence in the top 10, or None if it is not there."""
    hits = retriever.retrieve(question, k=10, reranker=reranker)
    for rank, (ev, _, _) in enumerate(hits, start=1):
        if ev.id == gold:
            return rank
    return None


def _run(retriever, text_only, qa, k, reranker=None):
    rows = []
    for q in qa:
        hits = retriever.retrieve(q["question"], k=k, reranker=reranker)
        hit_ids = [ev.id for ev, _, _ in hits]
        gold = q["gold_evidence"]
        recall = 1.0 if gold in hit_ids else 0.0
        gold_cits = set(q["gold_citations"])
        got_cits = set()
        for ev, _, _ in hits:
            got_cits.add(format_citation(ev))
        prec = (
            len(gold_cits & got_cits) / len(got_cits) if got_cits else 0.0
        )
        ans = answer(retriever, q["question"], k=k, reranker=reranker)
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
                "gold_rank": _gold_rank(retriever, q["question"], gold,
                                        reranker=reranker),
            }
        )
    return rows


def _summarise(rows, k):
    n = len(rows)
    out = {
        "n": n,
        "recall@%d" % k: sum(r["recall@%d" % k] for r in rows) / n,
        "citation_precision": sum(r["citation_precision"] for r in rows) / n,
        "answer_hit": sum(r["answer_hit"] for r in rows) / n,
        "text_only_recall@%d" % k: sum(r["text_only_recall@%d" % k] for r in rows)
        / n,
    }
    out["ci95"] = {
        "recall@%d" % k: bootstrap_ci([r["recall@%d" % k] for r in rows]),
        "citation_precision": bootstrap_ci(
            [r["citation_precision"] for r in rows]),
        "answer_hit": bootstrap_ci([r["answer_hit"] for r in rows]),
        "text_only_recall@%d" % k: bootstrap_ci(
            [r["text_only_recall@%d" % k] for r in rows]),
    }
    out["ci95_method"] = (
        "percentile bootstrap over questions, %d resamples, seed %d"
        % (N_BOOT, BOOT_SEED)
    )
    return out


def evaluate(evidence, qa, k=3, reranker=None):
    retriever = Retriever(evidence)
    text_only = Retriever([e for e in evidence if e.kind == "text"])
    lexical_rows = _run(retriever, text_only, qa, k)
    result = _summarise(lexical_rows, k)
    result["rows"] = lexical_rows
    if reranker is not None:
        reranked_rows = _run(retriever, text_only, qa, k, reranker=reranker)
        reranked = _summarise(reranked_rows, k)
        # Headline metrics are the reranked run; keep the lexical run
        # alongside under lexical_ keys for the before/after comparison.
        result["lexical_recall@%d" % k] = result["recall@%d" % k]
        result["lexical_citation_precision"] = result["citation_precision"]
        result["lexical_answer_hit"] = result["answer_hit"]
        result["lexical_ci95"] = result["ci95"]
        result["lexical_rows"] = lexical_rows
        result["recall@%d" % k] = reranked["recall@%d" % k]
        result["citation_precision"] = reranked["citation_precision"]
        result["answer_hit"] = reranked["answer_hit"]
        result["text_only_recall@%d" % k] = reranked["text_only_recall@%d" % k]
        result["ci95"] = reranked["ci95"]
        result["ci95_method"] = reranked["ci95_method"]
        result["rows"] = reranked_rows
        result["reranker"] = getattr(reranker, "name", type(reranker).__name__)
    return result
