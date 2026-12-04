"""Tests for the multimodal document agent.

Ingestion tests use a small synthetic PDF built with PyMuPDF, so they need
no downloaded paper. Retrieval and answering tests use in-memory evidence.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.answer import answer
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
