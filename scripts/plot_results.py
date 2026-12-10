"""Plot evaluation figures from real results.

Reads data/evidence.jsonl and data/qa.json, re-runs the evaluation at
k = 1, 2, 3, 5 with the semantic reranker, and writes two figures:

- figures/recall_at_k.png: recall@k, multimodal agent vs text-only baseline
- figures/per_modality.png: recall@3, answer hit and citation precision
  grouped by the gold evidence kind of each question (table, figure, text)

Usage:
    python -m scripts.plot_results

Requires matplotlib (see requirements-dev.txt). No numbers are hard coded;
every value comes from a real evaluation run.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluate import evaluate, load_qa
from src.ingest import load_evidence

ROOT = Path(__file__).resolve().parent.parent
NAVY = "#1f4e79"
TEAL = "#2e7d6f"
AMBER = "#b7791f"
GREY = "#8a8a8a"
LIGHT_GRID = "#d9dee5"


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9aa5b1")
    ax.spines["bottom"].set_color("#9aa5b1")
    ax.tick_params(colors="#333333", labelsize=11)
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_recall_at_k(evidence, qa, out, reranker=None):
    ks = [1, 2, 3, 5]
    multi, text_only = [], []
    for k in ks:
        r = evaluate(evidence, qa, k=k, reranker=reranker)
        multi.append(r["recall@%d" % k])
        text_only.append(r["text_only_recall@%d" % k])
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(ks, multi, marker="o", color=NAVY, linewidth=2.2,
            label="Multimodal agent")
    ax.plot(ks, text_only, marker="s", color=GREY, linewidth=2.0,
            label="Text-only baseline")
    for x, y in zip(ks, multi):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=10, color=NAVY)
    for x, y in zip(ks, text_only):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=10, color=GREY)
    ax.set_xticks(ks)
    ax.set_xticklabels(["k = 1", "k = 2", "k = 3", "k = 5"])
    ax.set_xlabel("Retrieved items (k)", fontsize=12, color="#333333")
    ax.set_ylabel("Recall@k", fontsize=12, color="#333333")
    ax.set_title("Recall@k on 12 JudgeBench questions", fontsize=13,
                 color="#1a1a1a", pad=10)
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return list(zip(ks, multi, text_only))


def plot_per_modality(qa, rows, out):
    groups = defaultdict(list)
    for q, row in zip(qa, rows):
        groups[q["gold_evidence"].split("-")[0]].append(row)
    order = ["table", "figure", "text"]
    labels = ["Table (n = 6)", "Figure (n = 3)", "Text (n = 3)"]
    metrics = [("recall@3", "Recall@3", NAVY),
               ("answer_hit", "Answer hit", TEAL),
               ("citation_precision", "Citation precision", AMBER)]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x = range(len(order))
    width = 0.24
    for i, (key, name, color) in enumerate(metrics):
        vals = [sum(r[key] for r in groups[kind]) / len(groups[kind])
                for kind in order]
        bars = ax.bar([p + (i - 1) * width for p in x], vals, width,
                      label=name, color=color)
        for bar, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, v),
                        textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=10, color="#333333")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Score", fontsize=12, color="#333333")
    ax.set_title("Performance by gold evidence kind (k = 3)",
                 fontsize=13, color="#1a1a1a", pad=10)
    ax.set_ylim(0, 1.18)
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    evidence = load_evidence(ROOT / "data" / "evidence.jsonl")
    qa = load_qa(ROOT / "data" / "qa.json")
    from src.rerank import SemanticRanker

    reranker = SemanticRanker()
    figdir = ROOT / "figures"
    figdir.mkdir(exist_ok=True)
    curve = plot_recall_at_k(evidence, qa, figdir / "recall_at_k.png",
                             reranker=reranker)
    with open(ROOT / "results" / "results.json", encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    plot_per_modality(qa, rows, figdir / "per_modality.png")
    for k, m, t in curve:
        print(f"k={k} multimodal={m:.3f} text-only={t:.3f}")
    print("Saved figures/recall_at_k.png and figures/per_modality.png")


if __name__ == "__main__":
    main()
