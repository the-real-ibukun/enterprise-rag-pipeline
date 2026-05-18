"""
serve.py - FastAPI serving layer for the enterprise RAG pipeline.

Exposes:
  POST /query          - Single query with retrieved context + generation
  POST /query/stream   - Streaming response
  GET  /health         - Readiness probe
  GET  /metrics        - Prometheus-compatible metrics
"""

import os
import time
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from retriever import Retriever
from generator import Generator
from evaluator import RAGEvaluator
from observability import MetricsCollector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT = os.environ["GCP_PROJECT"]
INDEX_ID = os.environ["VERTEX_INDEX_ID"]
LOCATION = os.environ.get("GCP_LOCATION", "us-central1")

# ── Singletons initialised at startup ─────────────────────────────────────────
retriever: Retriever = None
generator: Generator = None
metrics: MetricsCollector = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever, generator, metrics
    logger.info("Initialising RAG pipeline components...")
    retriever = Retriever(project=PROJECT, index_id=INDEX_ID, location=LOCATION, top_k=5)
    generator = Generator(project=PROJECT, location=LOCATION)
    metrics = MetricsCollector()
    logger.info("Ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Enterprise RAG Pipeline",
    description="Production RAG on Vertex AI + Gemini 1.5 Pro",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request / Response models ──────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    filters: dict | None = None
    evaluate: bool = False  # Run inline eval (slower; for testing)


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    metrics: dict


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok", "model": "gemini-1.5-pro", "index": INDEX_ID}


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    t0 = time.perf_counter()
    try:
        retrieval = retriever.retrieve(request.question, filters=request.filters)
        response = generator.generate(request.question, retrieval)

        total_ms = (time.perf_counter() - t0) * 1000
        metrics.record(
            latency_ms=total_ms,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cost_usd=response.cost_usd,
        )

        result = response.to_dict()
        result["metrics"]["total_latency_ms"] = round(total_ms, 1)
        result["metrics"]["retrieval_ms"] = round(retrieval.retrieval_ms, 1)

        if request.evaluate:
            evaluator = RAGEvaluator(project=PROJECT, location=LOCATION)
            eval_result = evaluator.evaluate(
                question=request.question,
                context=retrieval.context,
                answer=response.answer,
                chunks=[c.content for c in retrieval.chunks],
            )
            result["eval"] = {
                "faithfulness": eval_result.faithfulness,
                "answer_relevance": eval_result.answer_relevance,
                "context_precision": eval_result.context_precision,
                "passed": eval_result.passed,
            }

        return result

    except Exception as e:
        logger.exception("Error processing query")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/stream")
async def query_stream(request: QueryRequest):
    retrieval = retriever.retrieve(request.question, filters=request.filters)

    async def token_stream():
        for token in generator.stream(request.question, retrieval):
            yield token

    return StreamingResponse(token_stream(), media_type="text/plain")


@app.get("/metrics")
async def get_metrics():
    return metrics.summary()
