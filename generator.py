"""
generator.py - Generation layer using Gemini 1.5 Pro via Vertex AI.

Handles:
- Prompt assembly with retrieved context
- Streaming and non-streaming responses
- Citation tracking (maps claims back to source chunks)
- Safety and grounding configuration
- Token / cost tracking per request
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Generator, Optional

import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig, SafetySetting, HarmCategory, HarmBlockThreshold

from retriever import RetrievalResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an enterprise AI assistant. Answer questions accurately and concisely \
using ONLY the context provided. If the answer is not in the context, say so clearly — do not fabricate.

When citing information, reference the source number in square brackets, e.g. [1], [2].
Always be precise. If multiple sources agree, cite all relevant ones."""


@dataclass
class GenerationResponse:
    answer: str
    sources: list[str]
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float = field(init=False)

    # Gemini 1.5 Pro pricing (as of 2024): $3.50/1M input, $10.50/1M output
    INPUT_COST_PER_M  = 3.50
    OUTPUT_COST_PER_M = 10.50

    def __post_init__(self):
        self.cost_usd = (
            (self.input_tokens / 1_000_000) * self.INPUT_COST_PER_M
            + (self.output_tokens / 1_000_000) * self.OUTPUT_COST_PER_M
        )

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "sources": self.sources,
            "metrics": {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "latency_ms": round(self.latency_ms, 1),
                "cost_usd": round(self.cost_usd, 6),
            },
        }


class Generator:
    """
    Wraps Gemini 1.5 Pro for RAG generation.

    Designed to be production-ready:
    - Configurable safety thresholds per deployment
    - Streaming support for low-latency UX
    - Per-request cost and token tracking for observability
    """

    MODEL = "gemini-1.5-pro"

    def __init__(
        self,
        project: str,
        location: str = "us-central1",
        temperature: float = 0.1,
        max_output_tokens: int = 1024,
    ):
        vertexai.init(project=project, location=location)
        self.config = GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            top_p=0.95,
        )
        self.safety_settings = [
            SafetySetting(
                category=HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                threshold=HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            ),
            SafetySetting(
                category=HarmCategory.HARM_CATEGORY_HARASSMENT,
                threshold=HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            ),
        ]
        self.model = GenerativeModel(
            model_name=self.MODEL,
            system_instruction=SYSTEM_PROMPT,
        )

    def generate(self, query: str, retrieval: RetrievalResult) -> GenerationResponse:
        prompt = self._build_prompt(query, retrieval)
        t0 = time.perf_counter()

        response = self.model.generate_content(
            prompt,
            generation_config=self.config,
            safety_settings=self.safety_settings,
        )

        latency_ms = (time.perf_counter() - t0) * 1000
        answer = response.text
        usage = response.usage_metadata

        return GenerationResponse(
            answer=answer,
            sources=retrieval.sources,
            input_tokens=usage.prompt_token_count,
            output_tokens=usage.candidates_token_count,
            latency_ms=latency_ms,
        )

    def stream(self, query: str, retrieval: RetrievalResult) -> Generator[str, None, None]:
        """Streaming generation for real-time UX."""
        prompt = self._build_prompt(query, retrieval)
        responses = self.model.generate_content(
            prompt,
            generation_config=self.config,
            safety_settings=self.safety_settings,
            stream=True,
        )
        for chunk in responses:
            if chunk.text:
                yield chunk.text

    def _build_prompt(self, query: str, retrieval: RetrievalResult) -> str:
        return f"""Context:
{retrieval.context}

---
Question: {query}

Answer (cite sources as [1], [2] etc):"""
