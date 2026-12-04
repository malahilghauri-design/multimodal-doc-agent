"""Extractive answering with citations.

The answer is built only from retrieved evidence. Every claim carries a
citation of the form [Table 2, p. 7] or [Figure 1, p. 3]. If no evidence
passes the score threshold, the agent says so instead of guessing.
"""
from .retrieve import Retriever

MIN_SCORE = 0.05  # minimum TF-IDF cosine similarity to count as evidence


def _table_row_for(question, table_text):
    """If the question names a model or method, return the data row that
    mentions it, so the answer can quote the exact numbers. The header row
    and the separator row are skipped."""
    import re

    qwords = set(re.findall(r"[a-z0-9]+", question.lower()))
    lines = [ln for ln in table_text.splitlines() if ln.startswith("|")]
    data_rows = [ln for ln in lines[1:] if "---" not in ln]
    best = None
    for line in data_rows:
        cells = [c.strip().lower() for c in line.strip("|").split("|")]
        overlap = sum(1 for w in qwords if len(w) > 3 and any(w in c for c in cells))
        has_number = any(re.search(r"\d", c) for c in cells)
        score = overlap + (0.5 if has_number else 0.0)
        if overlap and (best is None or score > best[0]):
            best = (score, line.strip())
    return best[1] if best else None


def answer(retriever: Retriever, question, k=5):
    """Answer a question. Returns a dict with the answer text and citations."""
    hits = retriever.retrieve(question, k=k)
    hits = [(ev, s) for ev, s, tfidf in hits if tfidf >= MIN_SCORE]
    if not hits:
        return {
            "answer": "I could not find evidence for this in the document.",
            "citations": [],
            "evidence": [],
        }
    lines = []
    citations = []
    for ev, score in hits:
        cit = f"[{ev.ref}, p. {ev.page}]"
        citations.append(cit)
        if ev.kind == "table":
            row = _table_row_for(question, ev.text)
            quote = row if row else ev.text.splitlines()[0][:300]
            lines.append(f"{quote} {cit}")
        elif ev.kind == "figure":
            lines.append(f"{ev.text[:300]} {cit}")
        else:
            lines.append(f"{ev.text[:300]} {cit}")
    answer_text = (
        "Based on the document:\n"
        + "\n".join(f"- {line}" for line in lines)
    )
    return {
        "answer": answer_text,
        "citations": citations,
        "evidence": [ev.id for ev, _ in hits],
    }
