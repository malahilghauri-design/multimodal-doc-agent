"""Hybrid retrieval over evidence items.

Two rankers are fused with reciprocal rank fusion (RRF):
- TF-IDF cosine similarity (lexical, via scikit-learn).
- BM25 (lexical, implemented here, no extra dependency).

A query that names a modality ("table", "figure", "chart") gets a boost
for evidence of that kind, so a table question retrieves the table, not
just a paragraph that mentions it.
"""
import math
import re
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODALITY_WORDS = {
    "table": "table",
    "figure": "figure",
    "chart": "figure",
    "graph": "figure",
    "plot": "figure",
}

# Words that signal the answer is a number in a table.
VALUE_WORDS = {
    "accuracy", "score", "overall", "percent", "value", "how many",
    "rate", "result",
}

SPECIFIC_REF_RE = re.compile(r"(figure|table)\s*(\d+)", re.IGNORECASE)


def _tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = [_tokens(d) for d in docs]
        self.doc_len = [len(d) for d in self.docs]
        self.avg_len = sum(self.doc_len) / max(1, len(self.doc_len))
        self.df = Counter()
        for d in self.docs:
            for t in set(d):
                self.df[t] += 1
        self.n = len(self.docs)

    def scores(self, query):
        q = _tokens(query)
        out = []
        for i, doc in enumerate(self.docs):
            tf = Counter(doc)
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                idf = math.log(1 + (self.n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                denom = tf[t] + self.k1 * (
                    1 - self.b + self.b * self.doc_len[i] / self.avg_len
                )
                s += idf * tf[t] * (self.k1 + 1) / denom
            out.append(s)
        return out


def _search_text(ev):
    """Focused text used for retrieval. For a table this is the reference,
    title, column headers and row labels, not the full numeric grid, so a
    value question matches the table instead of drowning in numbers."""
    if ev.kind == "table":
        lines = ev.text.splitlines()
        title = lines[0] if lines else ""
        header = ""
        labels = []
        for ln in lines:
            if ln.startswith("|") and "---" not in ln:
                cells = [c.strip() for c in ln.strip("|").split("|")]
                if not header:
                    header = " ".join(cells)
                elif cells and cells[0]:
                    labels.append(cells[0])
        return f"{ev.ref} {title} {header} {' '.join(labels)}"
    return f"{ev.ref} {ev.text}"


class Retriever:
    def __init__(self, evidence, rrf_k=60, specific_boost=3.0,
                 modality_boost=1.5, value_boost=1.5,
                 use_tfidf=True, use_bm25=True):
        """evidence: list of Evidence. The boost and ranker settings are
        constructor arguments so ablations can vary them without editing
        code. Defaults are the shipped settings."""
        self.evidence = evidence
        self.rrf_k = rrf_k
        self.specific_boost = specific_boost
        self.modality_boost = modality_boost
        self.value_boost = value_boost
        self.use_tfidf = use_tfidf
        self.use_bm25 = use_bm25
        self.texts = [_search_text(e) for e in evidence]
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        self.tfidf = self.vectorizer.fit_transform(self.texts)
        self.bm25 = BM25(self.texts)

    def _modality_boost(self, query):
        q = query.lower()
        for word, kind in MODALITY_WORDS.items():
            if word in q:
                return kind
        return None

    def _specific_ref(self, query):
        """Return the named reference ('Figure 2', 'Table 1') if the query
        names one, else None."""
        m = SPECIFIC_REF_RE.search(query)
        if m:
            return f"{m.group(1).capitalize()} {m.group(2)}"
        return None

    def _value_seeking(self, query):
        q = set(_tokens(query))
        return bool(q & VALUE_WORDS)

    def retrieve(self, query, k=5, rrf_k=None, reranker=None, rerank_k=10):
        """Return the top-k evidence items as (evidence, rrf_score, tfidf_score).
        tfidf_score is the raw cosine similarity and is the relevance signal;
        rrf_score is only used for ranking. If a reranker is given, the top
        rerank_k lexical hits are re-ordered by it and the top k are returned.
        rrf_k defaults to the value set on the retriever."""
        if rrf_k is None:
            rrf_k = self.rrf_k
        tfidf_scores = cosine_similarity(
            self.vectorizer.transform([query]), self.tfidf
        )[0]
        bm25_scores = self.bm25.scores(query)
        fused = {}
        if self.use_tfidf:
            tfidf_rank = sorted(
                range(len(self.evidence)), key=lambda i: -tfidf_scores[i]
            )
            for rank, idx in enumerate(tfidf_rank):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
        if self.use_bm25:
            bm25_rank = sorted(range(len(self.evidence)), key=lambda i: -bm25_scores[i])
            for rank, idx in enumerate(bm25_rank):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
        boost_kind = self._modality_boost(query)
        specific_ref = self._specific_ref(query)
        value_seeking = self._value_seeking(query)
        # Apply boosts to the full ranking before slicing, so a named
        # figure or table can rise from anywhere in the list.
        boosted = {}
        for idx, score in fused.items():
            ev = self.evidence[idx]
            if specific_ref and ev.ref == specific_ref:
                score *= self.specific_boost
            elif boost_kind and ev.kind == boost_kind:
                score *= self.modality_boost
            if value_seeking and ev.kind == "table":
                score *= self.value_boost
            boosted[idx] = score
        ranked = sorted(boosted.items(), key=lambda kv: -kv[1])
        results = []
        for idx, score in ranked:
            ev = self.evidence[idx]
            results.append((ev, score, float(tfidf_scores[idx])))
        if reranker is not None:
            results = reranker.rerank(query, results[:rerank_k])
        return results[:k]
