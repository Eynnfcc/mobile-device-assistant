"""Hybrid search: BM25 and embeddings combined with Reciprocal Rank Fusion."""

from app.schema.device import SearchResult
from app.utils.bm25_index import BM25Index
from app.utils.embeddings import EmbeddingIndex, Encoder

# Standard RRF constant; it dampens the advantage of the very top ranks.
RRF_K = 60


class HybridSearch:
    def __init__(self, documents: list[str], encoder: Encoder):
        self._documents = documents
        self._bm25 = BM25Index(documents)
        self._embeddings = EmbeddingIndex(documents, encoder)

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        # RRF uses ranks, so the two incompatible score scales never need normalising.
        bm25_ranks = {doc: r for r, doc in enumerate(self._bm25.rank(query), start=1)}
        semantic_ranks = {doc: r for r, doc in enumerate(self._embeddings.rank(query), start=1)}

        results = []
        for doc, semantic_rank in semantic_ranks.items():
            bm25_rank = bm25_ranks.get(doc)
            score = 1 / (RRF_K + semantic_rank)
            if bm25_rank is not None:
                score += 1 / (RRF_K + bm25_rank)
            results.append(
                SearchResult(
                    document=self._documents[doc],
                    score=score,
                    bm25_rank=bm25_rank,
                    semantic_rank=semantic_rank,
                )
            )
        results.sort(key=lambda r: -r.score)
        return results[:top_k]
