"""Tests for the multimodal document agent.

Ingestion tests use a small synthetic PDF built with PyMuPDF, so they need
no downloaded paper. Retrieval and answering tests use in-memory evidence.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.answer import answer, format_citation
from src.ingest import Evidence, ingest_pdf
from src.retrieve import BM25, Retriever


def _make_pdf(path):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Table 1: Model accuracy on the test set.",
        fontsize=11,
    )
    page.insert_text(
        (72, 110),
        "The model reaches 90 percent accuracy on math questions.",
        fontsize=11,
    )
    page.insert_text(
        (72, 150),
        "Figure 1: Accuracy by category.",
        fontsize=11,
    )
    page.insert_text(
        (72, 190),
        "As Figure 1 shows, math is the strongest category.",
        fontsize=11,
    )
    # A real table: grid lines plus cell text, so find_tables detects it.
    x0, y0 = 72, 300
    col_w = [80, 80, 80]
    row_h = 20
    total_w = sum(col_w)
    for r in range(4):
        y = y0 + r * row_h
        page.draw_line((x0, y), (x0 + total_w, y))
    x = x0
    for w in col_w:
        page.draw_line((x, y0), (x, y0 + 3 * row_h))
        x += w
    page.draw_line((x0 + total_w, y0), (x0 + total_w, y0 + 3 * row_h))
    headers = ["Model", "Math", "Coding"]
    rows = [["Alpha", "90", "80"], ["Beta", "70", "60"]]
    for c, h in enumerate(headers):
        page.insert_text((x0 + sum(col_w[:c]) + 4, y0 + 15), h, fontsize=11)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            page.insert_text(
                (x0 + sum(col_w[:c]) + 4, y0 + (r + 1) * row_h + 15),
                val,
                fontsize=11,
            )
    doc.save(path)


def test_ingest_synthetic_pdf(tmp_path):
    pdf = tmp_path / "test.pdf"
    _make_pdf(str(pdf))
    ev = ingest_pdf(str(pdf))
    kinds = {e.kind for e in ev}
    assert "text" in kinds
    refs = [e.ref for e in ev]
    assert any(r.startswith("Table 1") for r in refs), refs
    assert any(r.startswith("Figure 1") for r in refs), refs


def test_bm25_ranks_relevant_first():
    bm25 = BM25(["the cat sat on the mat", "quantum computing qubits"])
    scores = bm25.scores("quantum qubits")
    assert scores[1] > scores[0]


def test_retriever_returns_best_match():
    ev = [
        Evidence(id="t1", kind="text", page=1, ref="p. 1",
                 text="Photosynthesis converts sunlight into chemical energy in plants."),
        Evidence(id="t2", kind="text", page=2, ref="p. 2",
                 text="The mitochondria produce ATP through oxidative phosphorylation."),
        Evidence(id="tb1", kind="table", page=3, ref="Table 1",
                 text="Model accuracy table\n| Model | Accuracy |\n| Alpha | 90 |"),
    ]
    r = Retriever(ev)
    hits = r.retrieve("Which model has the highest accuracy in the table?", k=2)
    assert hits[0][0].id == "tb1", [h[0].id for h in hits]


def test_answer_cites_table():
    ev = [
        Evidence(id="t1", kind="text", page=1, ref="p. 1",
                 text="Photosynthesis converts sunlight into chemical energy in plants."),
        Evidence(id="tb1", kind="table", page=3, ref="Table 1",
                 text="Model accuracy\n| Model | Accuracy |\n| Alpha | 90 |\n| Beta | 70 |"),
    ]
    r = Retriever(ev)
    res = answer(r, "What is the accuracy of Alpha in the table?", k=2)
    assert "Table 1" in res["answer"]
    assert "90" in res["answer"]
    assert res["citations"]


def test_answer_no_evidence():
    ev = [
        Evidence(id="t1", kind="text", page=1, ref="p. 1",
                 text="Photosynthesis converts sunlight into chemical energy in plants."),
    ]
    r = Retriever(ev)
    res = answer(r, "What is the capital of France?", k=2)
    assert "could not find" in res["answer"]


def test_format_citation_text_has_no_double_page():
    text_ev = Evidence(id="t1", kind="text", page=3, ref="p. 3",
                       text="Some paragraph.")
    table_ev = Evidence(id="tb1", kind="table", page=7, ref="Table 1",
                        text="| Model | Score |\n| A | 90 |")
    assert format_citation(text_ev) == "[p. 3]"
    assert format_citation(table_ev) == "[Table 1, p. 7]"


def test_answer_text_citation_is_not_malformed():
    ev = [
        Evidence(id="t1", kind="text", page=3, ref="p. 3",
                 text="JudgeBench contains 350 response pairs across four categories."),
    ]
    r = Retriever(ev)
    res = answer(r, "How many response pairs does JudgeBench contain?", k=1)
    assert "[p. 3, p. 3]" not in res["answer"]
    assert "[p. 3]" in res["citations"]


def _make_pdf_caption_below(path):
    """A table whose caption sits below it, with an unrelated caption
    further above: the table must take the caption below, not above."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 200), "Table 8: An earlier table.", fontsize=11)
    x0, y0 = 72, 300
    col_w = [80, 80]
    row_h = 20
    total_w = sum(col_w)
    for r in range(3):
        y = y0 + r * row_h
        page.draw_line((x0, y), (x0 + total_w, y))
    x = x0
    for w in col_w:
        page.draw_line((x, y0), (x, y0 + 2 * row_h))
        x += w
    page.draw_line((x0 + total_w, y0), (x0 + total_w, y0 + 2 * row_h))
    page.insert_text((x0 + 4, y0 + 15), "Model", fontsize=11)
    page.insert_text((x0 + 84, y0 + 15), "Score", fontsize=11)
    page.insert_text((x0 + 4, y0 + 35), "Alpha", fontsize=11)
    page.insert_text((x0 + 84, y0 + 35), "90", fontsize=11)
    page.insert_text((72, 375), "Table 9: Scores by model.", fontsize=11)
    doc.save(path)


def test_ingest_matches_caption_below_table(tmp_path):
    pdf = tmp_path / "below.pdf"
    _make_pdf_caption_below(str(pdf))
    ev = ingest_pdf(str(pdf))
    tables = [e for e in ev if e.kind == "table"]
    assert len(tables) == 1
    assert tables[0].ref == "Table 9", tables[0].ref


class _ReverseReranker:
    """Stub reranker for plumbing tests: reverses the lexical order."""

    name = "reverse-stub"

    def rerank(self, query, hits):
        return list(reversed(hits))


def _synthetic_evidence():
    return [
        Evidence(id="t1", kind="text", page=1, ref="p. 1",
                 text="Photosynthesis converts sunlight into chemical energy in plants."),
        Evidence(id="t2", kind="text", page=2, ref="p. 2",
                 text="The mitochondria produce ATP through oxidative phosphorylation."),
        Evidence(id="tb1", kind="table", page=3, ref="Table 1",
                 text="Model accuracy table\n| Model | Accuracy |\n| Alpha | 90 |"),
    ]


def _synthetic_qa():
    return [
        {"question": "Which model has the highest accuracy in the table?",
         "gold_evidence": "tb1", "gold_citations": ["[Table 1, p. 3]"],
         "expected": "90"},
        {"question": "What converts sunlight into chemical energy?",
         "gold_evidence": "t1", "gold_citations": ["[p. 1]"],
         "expected": "Photosynthesis"},
    ]


def test_retriever_config_options():
    ev = _synthetic_evidence()
    for kwargs in ({"use_bm25": False}, {"use_tfidf": False},
                   {"rrf_k": 10}, {"specific_boost": 1.0,
                                   "modality_boost": 1.0,
                                   "value_boost": 1.0}):
        r = Retriever(ev, **kwargs)
        hits = r.retrieve("Which model has the highest accuracy in the table?", k=2)
        assert hits, kwargs
        assert hits[0][0].id == "tb1", (kwargs, [h[0].id for h in hits])


def test_retrieve_reranker_plumbing():
    ev = _synthetic_evidence()
    r = Retriever(ev)
    plain = r.retrieve("accuracy model table", k=3)
    reranked = r.retrieve("accuracy model table", k=3,
                          reranker=_ReverseReranker())
    assert [h[0].id for h in reranked] == [h[0].id for h in reversed(plain)]


def test_bootstrap_ci_is_deterministic_and_contains_mean():
    from src.evaluate import bootstrap_ci

    values = [1.0] * 10 + [0.0] * 2
    lo, hi = bootstrap_ci(values)
    assert bootstrap_ci(values) == [lo, hi]
    assert 0.0 <= lo <= sum(values) / len(values) <= hi <= 1.0


def test_evaluate_reports_ci():
    from src.evaluate import evaluate

    res = evaluate(_synthetic_evidence(), _synthetic_qa(), k=2)
    assert res["n"] == 2
    assert "ci95" in res and "recall@2" in res["ci95"]
    lo, hi = res["ci95"]["recall@2"]
    assert 0.0 <= lo <= res["recall@2"] <= hi <= 1.0
    assert res["ci95_method"].startswith("percentile bootstrap")


def test_evaluate_with_reranker_keeps_lexical_run():
    from src.evaluate import evaluate

    res = evaluate(_synthetic_evidence(), _synthetic_qa(), k=2,
                   reranker=_ReverseReranker())
    assert "lexical_recall@2" in res
    assert "lexical_ci95" in res
    assert res["reranker"] == "reverse-stub"
    assert "lexical_rows" in res and len(res["lexical_rows"]) == 2


def test_answer_quotes_best_sentence_not_first_300_chars():
    from src.answer import answer

    filler = ("This paragraph opens with a long stretch of background about "
              "judges and benchmarks and datasets and evaluation methods "
              "that goes on and on without ever stating the comparison. "
              "It keeps going with more background about human preference "
              "and factual correctness and logical reasoning tasks. ")
    text = (filler + "Many strong models perform just slightly better than "
            "random guessing on this benchmark. A closing sentence follows.")
    ev = [Evidence(id="t1", kind="text", page=1, ref="p. 1", text=text)]
    r = Retriever(ev)
    res = answer(r, "How does GPT-4o perform compared to random guessing?",
                 k=1)
    assert "slightly better than random guessing" in res["answer"]

