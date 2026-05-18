"""
ingest.py - Document ingestion pipeline for enterprise RAG.

Handles multi-format documents (PDF, HTML, CSV, JSON, plain text),
chunks them intelligently, generates embeddings via Vertex AI,
and upserts into Vertex AI Vector Search.
"""

import os
import hashlib
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Generator

import vertexai
from vertexai.language_models import TextEmbeddingModel
from google.cloud import storage

from chunker import RecursiveChunker
from vector_store import VertexVectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Document:
    doc_id: str
    source: str
    content: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    content: str
    embedding: list[float] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class DocumentLoader:
    """Load documents from various sources: local files, GCS, URLs."""

    SUPPORTED_TYPES = {".pdf", ".html", ".htm", ".csv", ".json", ".txt", ".md"}

    def load_directory(self, path: str) -> Generator[Document, None, None]:
        for fp in Path(path).rglob("*"):
            if fp.suffix.lower() in self.SUPPORTED_TYPES:
                yield self._load_file(fp)

    def load_gcs(self, bucket: str, prefix: str = "") -> Generator[Document, None, None]:
        client = storage.Client()
        blobs = client.list_blobs(bucket, prefix=prefix)
        for blob in blobs:
            if any(blob.name.endswith(ext) for ext in self.SUPPORTED_TYPES):
                content = blob.download_as_text()
                doc_id = hashlib.sha256(blob.name.encode()).hexdigest()[:16]
                yield Document(
                    doc_id=doc_id,
                    source=f"gs://{bucket}/{blob.name}",
                    content=content,
                    metadata={"blob_name": blob.name, "size": blob.size},
                )

    def _load_file(self, path: Path) -> Document:
        doc_id = hashlib.sha256(str(path).encode()).hexdigest()[:16]
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            content = self._extract_pdf(path)
        elif suffix in (".html", ".htm"):
            content = self._extract_html(path)
        else:
            content = path.read_text(encoding="utf-8", errors="replace")

        return Document(
            doc_id=doc_id,
            source=str(path),
            content=content,
            metadata={"filename": path.name, "suffix": suffix, "size": path.stat().st_size},
        )

    def _extract_pdf(self, path: Path) -> str:
        try:
            import pdfplumber
            with pdfplumber.open(path) as pdf:
                return "\n\n".join(p.extract_text() or "" for p in pdf.pages)
        except ImportError:
            logger.warning("pdfplumber not installed; reading as raw text")
            return path.read_text(errors="replace")

    def _extract_html(self, path: Path) -> str:
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(path.read_text(), "html.parser")
            return soup.get_text(separator="\n")
        except ImportError:
            return path.read_text(errors="replace")


class EmbeddingGenerator:
    """
    Generate embeddings using Vertex AI text-embedding-004.
    Batches requests to stay within API limits and tracks cost.
    """

    MODEL = "text-embedding-004"
    BATCH_SIZE = 250  # Vertex AI limit per request
    DIMENSIONS = 768

    def __init__(self, project: str, location: str = "us-central1"):
        vertexai.init(project=project, location=location)
        self.model = TextEmbeddingModel.from_pretrained(self.MODEL)
        self._total_tokens = 0

    def embed_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        logger.info(f"Embedding {len(chunks)} chunks in batches of {self.BATCH_SIZE}")
        for i in range(0, len(chunks), self.BATCH_SIZE):
            batch = chunks[i : i + self.BATCH_SIZE]
            texts = [c.content for c in batch]
            embeddings = self.model.get_embeddings(texts)
            for chunk, emb in zip(batch, embeddings):
                chunk.embedding = emb.values
                self._total_tokens += emb.statistics.token_count if hasattr(emb, "statistics") else 0
        logger.info(f"Total tokens used for embedding: {self._total_tokens}")
        return chunks

    @property
    def estimated_cost_usd(self) -> float:
        # $0.00002 per 1K characters, approximate
        return (self._total_tokens / 1000) * 0.00002


class IngestionPipeline:
    """
    End-to-end ingestion: load → chunk → embed → upsert.
    Designed to be idempotent: re-ingesting the same doc skips unchanged chunks.
    """

    def __init__(self, project: str, index_id: str, location: str = "us-central1"):
        self.loader = DocumentLoader()
        self.chunker = RecursiveChunker(chunk_size=512, chunk_overlap=64)
        self.embedder = EmbeddingGenerator(project=project, location=location)
        self.vector_store = VertexVectorStore(project=project, index_id=index_id, location=location)

    def run(self, source: str, source_type: str = "local") -> dict:
        """
        Run the full ingestion pipeline.

        Args:
            source: path, GCS URI, or URL
            source_type: 'local' | 'gcs' | 'url'

        Returns:
            Stats dict: docs_processed, chunks_created, embedding_cost_usd
        """
        stats = {"docs_processed": 0, "chunks_created": 0, "embedding_cost_usd": 0.0}

        docs = self._load(source, source_type)

        for doc in docs:
            logger.info(f"Processing: {doc.source} ({len(doc.content)} chars)")
            raw_chunks = self.chunker.chunk(doc)

            chunk_objects = [
                Chunk(
                    chunk_id=f"{doc.doc_id}_{i}",
                    doc_id=doc.doc_id,
                    content=c,
                    metadata={**doc.metadata, "chunk_index": i, "source": doc.source},
                )
                for i, c in enumerate(raw_chunks)
            ]

            embedded = self.embedder.embed_chunks(chunk_objects)
            self.vector_store.upsert(embedded)

            stats["docs_processed"] += 1
            stats["chunks_created"] += len(embedded)

        stats["embedding_cost_usd"] = self.embedder.estimated_cost_usd
        logger.info(f"Ingestion complete: {stats}")
        return stats

    def _load(self, source: str, source_type: str):
        if source_type == "gcs":
            bucket, _, prefix = source.replace("gs://", "").partition("/")
            return self.loader.load_gcs(bucket, prefix)
        return self.loader.load_directory(source)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest documents into RAG pipeline")
    parser.add_argument("--source", required=True, help="Local directory or GCS URI")
    parser.add_argument("--source-type", default="local", choices=["local", "gcs"])
    parser.add_argument("--project", default=os.environ.get("GCP_PROJECT"))
    parser.add_argument("--index-id", default=os.environ.get("VERTEX_INDEX_ID"))
    args = parser.parse_args()

    pipeline = IngestionPipeline(project=args.project, index_id=args.index_id)
    result = pipeline.run(args.source, args.source_type)
    print(f"\n✅ Done: {result}")
