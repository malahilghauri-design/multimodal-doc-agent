"""Ingest a research paper PDF into evidence items.

Evidence kinds:
- text: a paragraph, with its page number.
- table: a detected table, rendered as markdown, with its caption and page.
- figure: a figure, represented by its caption plus the paragraph that
  discusses it, with its page.

A figure is represented by text (caption plus context), not by pixels:
this paper's figures are vector drawings, not embedded raster images, and
no vision model is available. The agent cites the figure and quotes the
text that describes it. This is stated in the README.
"""
import re
from dataclasses import dataclass, field

CAPTION_RE = re.compile(r"(Figure|Table)\s+(\d+)\s*[:.\-–—]?\s*([^\n]{0,120})")


@dataclass
class Evidence:
    id: str
    kind: str  # "text", "table", or "figure"
    page: int
    ref: str  # e.g. "Table 2", "Figure 1", "p. 5"
    text: str
    extra: dict = field(default_factory=dict)


def _table_to_markdown(rows):
    lines = []
    for i, row in enumerate(rows):
        cells = [(c or "").strip().replace("\n", " ") for c in row]
        lines.append("| " + " | ".join(cells) + " |")
        if i == 0:
            lines.append("| " + " | ".join(["---"] * len(cells)) + " |")
    return "\n".join(lines)


def _captions_on_page(page, kind):
    """Return [(label, title, y0)] for each caption of this kind on the page."""
    text = page.get_text()
    out = []
    for m in CAPTION_RE.finditer(text):
        if m.group(1).lower() != kind:
            continue
        label = f"{m.group(1)} {m.group(2)}"
        title = m.group(3).strip()
        rects = page.search_for(label)
        y0 = rects[0].y0 if rects else 0.0
        out.append((label, title, y0))
    return out


def ingest_pdf(path):
    """Parse a PDF into a list of Evidence items."""
    import pymupdf

    doc = pymupdf.open(path)
    evidence = []
    n_text = n_table = n_fig = 0
    seen_figures = {}
    for pageno, page in enumerate(doc, start=1):
        text = page.get_text()
        table_caps = _captions_on_page(page, "table")
        figure_caps = _captions_on_page(page, "figure")
        # Tables, matched to the nearest caption on the page. In this
        # paper the caption sits just below its table (about 14 points
        # under the table bottom), so matching only captions above the
        # table mislabels tables: the second table on page 7 and the
        # second table on page 18 both took the number of the table
        # above them. The gap is measured from the caption to the
        # nearer table edge, above or below.
        for table in page.find_tables().tables:
            rows = table.extract()
            if not rows or not any(any(c for c in r) for r in rows):
                continue
            bbox = table.bbox
            label, title = None, ""
            best_gap = None
            for lab, tit, y0 in table_caps:
                if y0 <= bbox[1]:
                    gap = bbox[1] - y0
                else:
                    gap = y0 - bbox[3]
                if best_gap is None or gap < best_gap:
                    label, title, best_gap = lab, tit, gap
            if label is None and table_caps:
                label, title = table_caps[0][0], table_caps[0][1]
            ref = label if label else f"Table (p. {pageno})"
            md = _table_to_markdown(rows)
            n_table += 1
            evidence.append(
                Evidence(
                    id=f"table-{n_table}",
                    kind="table",
                    page=pageno,
                    ref=ref,
                    text=(title + "\n" + md).strip(),
                    extra={"rows": len(rows)},
                )
            )
        # Figures, one evidence item per distinct figure number.
        for label, title, _y0 in figure_caps:
            if label in seen_figures:
                continue
            seen_figures[label] = pageno
            context = ""
            for para in text.split("\n\n"):
                if label.lower() in para.lower() and len(para) > len(title) + 20:
                    context = " ".join(para.split())
                    break
            n_fig += 1
            evidence.append(
                Evidence(
                    id=f"figure-{n_fig}",
                    kind="figure",
                    page=pageno,
                    ref=label,
                    text=(title + "\n" + context).strip(),
                )
            )
        # Text paragraphs, from the page block structure (one block is
        # roughly one paragraph). This is more robust than splitting the
        # flat text on blank lines.
        for block in page.get_text("blocks"):
            _x0, _y0, _x1, _y1, block_text, _no, block_type = block
            if block_type != 0:
                continue
            para = " ".join(block_text.split())
            if len(para) < 40:
                continue
            if CAPTION_RE.match(para):
                continue
            n_text += 1
            evidence.append(
                Evidence(
                    id=f"text-{n_text}",
                    kind="text",
                    page=pageno,
                    ref=f"p. {pageno}",
                    text=para,
                )
            )
    return evidence


def save_evidence(evidence, path):
    import json

    with open(path, "w", encoding="utf-8") as f:
        for e in evidence:
            f.write(
                json.dumps(
                    {
                        "id": e.id,
                        "kind": e.kind,
                        "page": e.page,
                        "ref": e.ref,
                        "text": e.text,
                    }
                )
                + "\n"
            )


def load_evidence(path):
    import json

    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out.append(Evidence(**d))
    return out
