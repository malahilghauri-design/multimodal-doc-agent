"""Generate results/headline.csv from measured results files.

Reads results/results.json and results/ablation.json. Computes Wilson
95 percent intervals for the binary metrics and the exact McNemar
test for P1 against B1 from the stored per-question rows. No number
is typed by hand.

Usage: python -m scripts.make_headline_table
"""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


def mcnemar_exact(a, b):
    """a, b: paired 0/1 lists. Returns (a_only, b_only, exact p)."""
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    n = a_only + b_only
    if n == 0:
        return a_only, b_only, 1.0
    tail = sum(math.comb(n, i) for i in range(min(a_only, b_only) + 1))
    return a_only, b_only, round(min(1.0, 2 * tail / 2 ** n), 4)


def main():
    r = json.loads((ROOT / "results" / "results.json").read_text())
    n = r["n"]
    rows = []
    def add(cond, metric, value, k, ci_boot):
        lo, hi = wilson(k, n)
        rows.append([cond, metric, n, k, round(value, 3), lo, hi,
                     round(ci_boot[0], 3), round(ci_boot[1], 3)])
    add("B0 text-only", "recall@3", r["text_only_recall@3"],
        round(r["text_only_recall@3"] * n), r["ci95"]["text_only_recall@3"])
    add("B1 lexical multimodal", "recall@3", r["lexical_recall@3"],
        round(r["lexical_recall@3"] * n), r["lexical_ci95"]["recall@3"])
    add("B1 lexical multimodal", "answer_hit", r["lexical_answer_hit"],
        round(r["lexical_answer_hit"] * n), r["lexical_ci95"]["answer_hit"])
    add("P1 reranked", "recall@3", r["recall@3"],
        round(r["recall@3"] * n), r["ci95"]["recall@3"])
    add("P1 reranked", "answer_hit", r["answer_hit"],
        round(r["answer_hit"] * n), r["ci95"]["answer_hit"])
    out = ROOT / "results" / "headline.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "metric", "n", "correct", "value",
                    "wilson95_low", "wilson95_high",
                    "bootstrap95_low", "bootstrap95_high"])
        w.writerows(rows)
        w.writerow(["P1 citation_precision", "citation_precision", n, "",
                    round(r["citation_precision"], 3), "", "",
                    round(r["ci95"]["citation_precision"][0], 3),
                    round(r["ci95"]["citation_precision"][1], 3)])
        w.writerow(["B1 citation_precision", "citation_precision", n, "",
                    round(r["lexical_citation_precision"], 3), "", "",
                    round(r["lexical_ci95"]["citation_precision"][0], 3),
                    round(r["lexical_ci95"]["citation_precision"][1], 3)])
    p1 = [int(row["recall@3"]) for row in r["rows"]]
    b1 = [int(row["recall@3"]) for row in r["lexical_rows"]]
    a_only, b_only, p = mcnemar_exact(p1, b1)
    print(f"Wrote {out}")
    for row in rows:
        print(row)
    print(f"McNemar P1 vs B1 recall@3: P1 only {a_only}, "
          f"B1 only {b_only}, exact p = {p}")


if __name__ == "__main__":
    main()
