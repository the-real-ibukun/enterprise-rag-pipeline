"""
retriever.py - Retrieval with semantic search, MMR diversity, and cross-encoder reranking.

This is the core of the RAG pipeline. It handles:
- Dense retrieval from Vertex AI Vector Search
- Maximal Marginal Relevance (MMR) for result diversity
- Cross-encoder reranking to push the most relevant chunks to the top
- Source attribution tracking for citations
"""

import logging
from dataclasses import dataclass
from typing import Optional

import vertexai
from vertexai.language_models import TextEmbeddingModel

from vector_store import VertexVectorStore

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    chunk_id: str
    content: str
    score: float
    source: str
    metadata: dict


@dataclass
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk]
    retrieval_ms: float
    reranking_ms: float

    @property
    def context(self) -> str:
        """Assembled context string for generation."""
        parts = []
        for i, c in enumerate(self.chunks, 1):
            parts.append(f"[{i}] Source: {c.source}\n{c.content}")
        return "\n\n---\n\n".join(parts)

    @property
    def sources(self) -> list[str]:
        return list(dict.fromkeys(c.source for c in self.chunks))


class MMRSelector:
    """
    Maximal Marginal Relevance selection.
    Balances relevance to query with diversity among selected chunks.
    Prevents the context window being dominated by near-duplicate passages.
    """

    def select(
        self,
        query_embedding: list[float],
        candidates: list[RetrievedChunk],
        k: int = 5,
        lambda_mult: float = 0.6,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        import numpy as np

        q = np.array(query_embedding)
        embeddings = {c.chunk_id: np.array(c.metadata.get("embedding", [])) for c in candidates}

        selected = []
        remaining = list(candidates)

        while len(selected) < k and remaining:
            best, best_score = None, float("-inf")
            for cand in remaining:
                emb = embeddings.get(cand.chunk_id)
                if emb is None or len(emb) == 0:
                    rel = cand.score
                else:
                    rel = float(np.dot(q, emb) / (np.linalg.norm(q) * np.linalg.norm(emb) + 1e-8))

                if not selected:
                    mmr = rel
                else:
                    max_sim = max(
                        float(np.dot(embeddings[s.chunk_id], emb) /
                              (np.linalg.norm(embeddings[s.chunk_id]) * np.linalg.norm(emb) + 1e-8))
                        for s in selected
                        if embeddings.get(s.chunk_id) is not None and len(embeddings.get(s.chunk_id, [])) > 0
                    ) if selected else 0
                    mmr = lambda_mult * rel - (1 - lambda_mult) * max_sim

                if mmr > best_score:
                    best_score = mmr
                    best = cand

            if best:
                selected.append(best)
                remaining.remove(best)

        return selected


class Retriever:
    """
    Main retrieval class.

    Flow:
        1. Embed query via Vertex AI
        2. ANN search in Vertex AI Vector Search (top-k * 3 candidates)
        3. MMR selection for diversity
        4. Optional cross-encoder reranking
        5. Return top-k results with source attribution
    """

    def __init__(
        self,
        project: str,
        index_id: str,
        location: str = "us-central1",
        top_k: int = 5,
        fetch_k: int = 20,
        use_reranker: bool = True,
    ):
        vertexai.init(project=project, location=location)
        self.embed_model = TextEmbeddingModel.from_pretrained("text-embedding-004")
        self.vector_store = VertexVectorStore(project=project, index_id=index_id, location=location)
        self.mmr = MMRSelector()
        self.top_k = top_k
        self.fetch_k = fetch_k
        self.use_reranker = use_reranker
        self._reranker = None

    def retrieve(self, query: str, filters: Optional[dict] = None) -> RetrievalResult:
        import time

        t0 = time.perf_counter()
        query_embedding = self.embed_model.get_embeddings([query])[0].values
        candidates = self.vector_store.search(query_embedding, k=self.fetch_k, filters=filters)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        # MMR diversity selection
        diverse = self.mmr.select(query_embedding, candidates, k=self.top_k * 2)

        # Cross-encoder reranking
        t1 = time.perf_counter()
        if self.use_reranker:
            reranked = self._rerank(query, diverse)
        else:
            reranked = diverse
        reranking_ms = (time.perf_counter() - t1) * 1000

        final = reranked[: self.top_k]
        logger.info(
            f"Retrieved {len(final)} chunks | retrieval={retrieval_ms:.1f}ms | reranking={reranking_ms:.1f}ms"
        )
        return RetrievalResult(
            query=query,
            chunks=final,
            retrieval_ms=retrieval_ms,
            reranking_ms=reranking_ms,
        )

    def _rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """
        Cross-encoder reranking using a lightweight model.
        Falls back to score-sorted order if reranker not available.
        """
        try:
            from sentence_transformers import CrossEncoder
            if self._reranker is None:
                self._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            pairs = [(query, c.content) for c in chunks]
            scores = self._reranker.predict(pairs)
            for chunk, score in zip(chunks, scores):
                chunk.score = float(score)
            return sorted(chunks, key=lambda c: c.score, reverse=True)
        except ImportError:
            logger.warning("sentence-transformers not available; skipping reranking")
            return sorted(chunks, key=lambda c: c.score, reverse=True)
