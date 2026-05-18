# Enterprise RAG Pipeline

A production-grade Retrieval-Augmented Generation (RAG) pipeline designed for enterprise deployments on Google Cloud Platform. Built to demonstrate the patterns used when deploying GenAI solutions for large organisations with fragmented data sources and strict security requirements.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     Client / API Layer                   │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                  Ingestion Pipeline                      │
│   PDF │ HTML │ CSV │ JSON │ Database connectors          │
│   Chunking → Embedding → Vector Store (Vertex AI)        │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│               Retrieval & Reranking                      │
│   Semantic Search → MMR Diversity → Cross-encoder rerank │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│              Generation (Gemini 1.5 Pro)                 │
│   Prompt assembly → Streaming → Citation tracking        │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│            Evaluation & Observability                    │
│   Faithfulness │ Answer relevance │ Latency │ Cost/req   │
└─────────────────────────────────────────────────────────┘
```

## Features

- **Multi-source ingestion**: PDFs, HTML, CSVs, databases, APIs
- **Vertex AI Vector Search** for scalable semantic retrieval
- **Gemini 1.5 Pro** for generation with grounding
- **Evaluation pipeline**: faithfulness, relevance, groundedness scores
- **Observability**: token/sec, cost-per-request, latency tracing via Cloud Trace
- **Security**: VPC-SC compatible, CMEK support, audit logging

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env  # Add your GCP project + credentials
python ingest.py --source ./data/
python serve.py
```

## Project Structure

```
enterprise-rag-pipeline/
├── ingest.py           # Document ingestion & chunking
├── embeddings.py       # Vertex AI embedding generation
├── vector_store.py     # Vertex AI Vector Search wrapper
├── retriever.py        # Retrieval + reranking logic
├── generator.py        # Gemini generation with citations
├── evaluator.py        # RAG evaluation pipeline
├── observability.py    # Metrics, tracing, cost tracking
├── serve.py            # FastAPI serving layer
├── tests/
│   ├── test_retrieval.py
│   ├── test_generation.py
│   └── test_eval.py
└── notebooks/
    └── rag_exploration.ipynb
```

## Relevance to Forward Deployed Engineering

This project was built to reflect real patterns encountered when deploying AI for enterprise customers:
- Data readiness issues (multi-format, inconsistent schemas)
- Integration with existing auth and security perimeters
- Evaluation frameworks to prove accuracy before go-live
- Cost and latency observability required for enterprise SLAs

## Tech Stack

- Python 3.11+
- Google Cloud: Vertex AI, Vector Search, Cloud Trace, Secret Manager
- Gemini 1.5 Pro via Vertex AI
- FastAPI, LangChain, ChromaDB (local dev)
- pytest, RAGAS (evaluation)
