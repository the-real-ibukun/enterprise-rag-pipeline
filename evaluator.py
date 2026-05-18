"""
evaluator.py - LLM-native evaluation pipeline for production RAG systems.

Tracks the metrics that matter for enterprise deployment sign-off:
- Faithfulness: Is the answer grounded in the retrieved context?
- Answer Relevance: Does the answer address the question?
- Context Precision: Are retrieved chunks actually useful?
- Groundedness: Fact-checking against retrieved sources

Designed to run as a CI gate before promoting a RAG config to production,
and as a continuous monitoring signal in production.
"""

import json
import logging
from dataclasses import dataclass
from typing import Optional

import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig

logger = logging.getLogger(__name__)

FAITHFULNESS_PROMPT = """You are an evaluator. Given a question, a context, and an answer, \
assess whether EVERY claim in the answer is directly supported by the context.

Return JSON only:
{{
  "score": <float 0.0-1.0>,
  "faithful_claims": <int>,
  "total_claims": <int>,
  "unfaithful_examples": [<string>, ...]
}}

Question: {question}
Context: {context}
Answer: {answer}"""

RELEVANCE_PROMPT = """You are an evaluator. Given a question and an answer, assess how well \
the answer addresses what was asked. Penalise answers that are evasive, incomplete, or off-topic.

Return JSON only:
{{
  "score": <float 0.0-1.0>,
  "reasoning": "<one sentence>"
}}

Question: {question}
Answer: {answer}"""

CONTEXT_PRECISION_PROMPT = """You are an evaluator. Given a question and a list of retrieved context chunks, \
assess what fraction of the chunks are actually relevant to answering the question.

Return JSON only:
{{
  "score": <float 0.0-1.0>,
  "relevant_chunks": <int>,
  "total_chunks": <int>
}}

Question: {question}
Chunks:
{chunks}"""


@dataclass
class EvalResult:
    question: str
    faithfulness: float
    answer_relevance: float
    context_precision: float
    passed: bool
    details: dict

    THRESHOLDS = {
        "faithfulness": 0.85,
        "answer_relevance": 0.75,
        "context_precision": 0.60,
    }

    @classmethod
    def from_scores(cls, question: str, faithfulness: float, relevance: float, precision: float, details: dict):
        passed = (
            faithfulness >= cls.THRESHOLDS["faithfulness"]
            and relevance >= cls.THRESHOLDS["answer_relevance"]
            and precision >= cls.THRESHOLDS["context_precision"]
        )
        return cls(
            question=question,
            faithfulness=faithfulness,
            answer_relevance=relevance,
            context_precision=precision,
            passed=passed,
            details=details,
        )

    def summary(self) -> str:
        status = "✅ PASS" if self.passed else "❌ FAIL"
        return (
            f"{status} | faithfulness={self.faithfulness:.2f} "
            f"relevance={self.answer_relevance:.2f} "
            f"precision={self.context_precision:.2f}"
        )


class RAGEvaluator:
    """
    Runs LLM-as-judge evaluation on RAG outputs.

    Use in CI:
        evaluator = RAGEvaluator(project="my-project")
        result = evaluator.evaluate(question, context, answer, chunks)
        assert result.passed, result.summary()

    Use for batch evaluation:
        results = evaluator.batch_evaluate(eval_dataset)
        evaluator.report(results)
    """

    MODEL = "gemini-1.5-flash"  # Fast + cheap for eval

    def __init__(self, project: str, location: str = "us-central1"):
        vertexai.init(project=project, location=location)
        self.model = GenerativeModel(self.MODEL)
        self.config = GenerationConfig(temperature=0.0, max_output_tokens=512)

    def evaluate(
        self,
        question: str,
        context: str,
        answer: str,
        chunks: Optional[list[str]] = None,
    ) -> EvalResult:
        faithfulness = self._score_faithfulness(question, context, answer)
        relevance = self._score_relevance(question, answer)
        precision = self._score_context_precision(question, chunks or []) if chunks else 0.5

        return EvalResult.from_scores(
            question=question,
            faithfulness=faithfulness["score"],
            relevance=relevance["score"],
            precision=precision["score"],
            details={"faithfulness": faithfulness, "relevance": relevance, "precision": precision},
        )

    def batch_evaluate(self, dataset: list[dict]) -> list[EvalResult]:
        """
        dataset: list of {"question": str, "context": str, "answer": str, "chunks": list[str]}
        """
        results = []
        for i, item in enumerate(dataset):
            logger.info(f"Evaluating {i+1}/{len(dataset)}: {item['question'][:60]}...")
            result = self.evaluate(**item)
            results.append(result)
            logger.info(result.summary())
        return results

    def report(self, results: list[EvalResult]) -> dict:
        passed = sum(1 for r in results if r.passed)
        avg_faith = sum(r.faithfulness for r in results) / len(results)
        avg_rel = sum(r.answer_relevance for r in results) / len(results)
        avg_prec = sum(r.context_precision for r in results) / len(results)

        report = {
            "total": len(results),
            "passed": passed,
            "pass_rate": passed / len(results),
            "avg_faithfulness": round(avg_faith, 3),
            "avg_relevance": round(avg_rel, 3),
            "avg_context_precision": round(avg_prec, 3),
        }
        print("\n── RAG Evaluation Report ──────────────────────")
        for k, v in report.items():
            print(f"  {k}: {v}")
        print("──────────────────────────────────────────────\n")
        return report

    def _call_model(self, prompt: str) -> dict:
        response = self.model.generate_content(prompt, generation_config=self.config)
        text = response.text.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            logger.warning(f"Could not parse JSON from evaluator: {text[:100]}")
            return {"score": 0.5}

    def _score_faithfulness(self, question: str, context: str, answer: str) -> dict:
        prompt = FAITHFULNESS_PROMPT.format(question=question, context=context[:3000], answer=answer)
        return self._call_model(prompt)

    def _score_relevance(self, question: str, answer: str) -> dict:
        prompt = RELEVANCE_PROMPT.format(question=question, answer=answer)
        return self._call_model(prompt)

    def _score_context_precision(self, question: str, chunks: list[str]) -> dict:
        chunks_str = "\n".join(f"[{i+1}] {c[:300]}" for i, c in enumerate(chunks))
        prompt = CONTEXT_PRECISION_PROMPT.format(question=question, chunks=chunks_str)
        return self._call_model(prompt)
