"""Keyword search with BM25."""

import re

from rank_bm25 import BM25Okapi

# Without this, words like "the" would count as keyword matches in a tiny catalog.
STOPWORDS = frozenset(
    "a an and are as at be best by can do does for from has have i in is it its me my of on "
    "or phone phones that the this to what which who with you".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, documents: list[str]):
        self._tokens = [tokenize(d) for d in documents]
        self._bm25 = BM25Okapi(self._tokens)

    def rank(self, query: str) -> list[int]:
        """Indices of documents sharing a keyword with the query, best first."""
        terms = tokenize(query)
        scores = self._bm25.get_scores(terms)
        matches = [i for i, doc in enumerate(self._tokens) if set(terms) & set(doc)]
        return sorted(matches, key=lambda i: -scores[i])
