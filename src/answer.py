"""Extractive answering with citations.

The answer is built only from retrieved evidence. Every claim carries a
citation of the form [Table 2, p. 7] or [Figure 1, p. 3]. If no evidence
passes the score threshold, the agent says so instead of guessing.
"""
import re

from .retrieve import Retriever

MIN_SCORE = 0.05  # minimum TF-IDF cosine similarity to count as evidence


def format_citation(ev):
    """Render one citation for an evidence item.

    Text items already carry their page as the reference ("p. 3"), so
    they cite as [p. 3]. Tables and figures cite as [Table 1, p. 7].
    Appending the page to a text reference would emit the malformed
    "[p. 3, p. 3]", which never matches a gold citation.
    """
    if ev.ref.startswith("p. "):
        return f"[{ev.ref}]"
    return f"[{ev.ref}, p. {ev.page}]"


def _best_sentence(question, text):
    """The sentence of a paragraph that shares the most words longer than
    3 characters with the question. Used for text evidence, so the answer
    quotes the sentence that answers the question instead of always the
    first 300 characters: in a long paragraph the answer can sit after
    the cut point, for example the random-guessing comparison at the end
    of the abstract. Returns None when no sentence shares a word."""
    qwords = {w for w in re.findall(r"[a-z0-9]+", question.lower())
              if len(w) > 3}
    sentences = [s.strip() for s in
                 re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
                 if len(s.strip()) > 20]
    best = None
    for s in sentences:
        overlap = len(qwords & set(re.findall(r"[a-z0-9]+", s.lower())))
        if overlap and (best is None or overlap > best[0]):
            best = (overlap, s)
    return best[1] if best else None


def _table_row_for(question, table_text):
    """If the question names a model or method, return the data row that
    mentions it, so the answer can quote the exact numbers. The header row
    and the separator row are skipped."""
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


def answer(retriever: Retriever, question, k=5, reranker=None):
    """Answer a question. Returns a dict with the answer text and citations."""
    hits = retriever.retrieve(question, k=k, reranker=reranker)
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
        cit = format_citation(ev)
        citations.append(cit)
        if ev.kind == "table":
            row = _table_row_for(question, ev.text)
            quote = row if row else ev.text.splitlines()[0][:300]
            lines.append(f"{quote} {cit}")
        elif ev.kind == "figure":
            lines.append(f"{ev.text[:300]} {cit}")
        else:
            sentence = _best_sentence(question, ev.text)
            quote = sentence if sentence else ev.text[:300]
            lines.append(f"{quote[:400]} {cit}")
    answer_text = (
        "Based on the document:\n"
        + "\n".join(f"- {line}" for line in lines)
    )
    return {
        "answer": answer_text,
        "citations": citations,
        "evidence": [ev.id for ev, _ in hits],
    }
