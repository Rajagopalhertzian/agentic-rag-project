"""Evaluation Framework with RAGAS and Custom Metrics."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from agentic_rag.config import get_settings
from agentic_rag.utils.logging import get_logger
from agentic_rag.graph import run_query
from agentic_rag.agents.state import AgentState

logger = get_logger(__name__)


@dataclass
class EvaluationSample:
    """Single evaluation sample."""
    question: str
    ground_truth: str
    contexts: list[str] = field(default_factory=list)
    answer: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    """Result of evaluation."""
    sample: EvaluationSample
    metrics: dict[str, float]
    agent_state: Optional[AgentState] = None
    duration_ms: float = 0.0


@dataclass
class EvaluationReport:
    """Aggregated evaluation report."""
    results: list[EvaluationResult]
    aggregate_metrics: dict[str, float]
    total_samples: int
    successful_samples: int
    failed_samples: int
    total_duration_ms: float


class RAGASEvaluator:
    """RAGAS-based evaluator for RAG systems."""

    def __init__(self):
        self._ragas_available = False
        self._metrics = {}

    async def initialize(self) -> None:
        """Initialize RAGAS metrics."""
        try:
            from ragas import evaluate
            from ragas.metrics import (
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
                context_relevancy,
            )
            self._ragas_available = True
            self._metrics = {
                "faithfulness": faithfulness,
                "answer_relevancy": answer_relevancy,
                "context_precision": context_precision,
                "context_recall": context_recall,
                "context_relevancy": context_relevancy,
            }
            logger.info("RAGAS evaluator initialized")
        except ImportError:
            logger.warning("RAGAS not available, using custom metrics only")
            self._ragas_available = False

    async def evaluate_sample(self, sample: EvaluationSample) -> dict[str, float]:
        """Evaluate a single sample."""
        metrics = {}

        if self._ragas_available:
            try:
                from datasets import Dataset
                from ragas import evaluate

                # Prepare dataset for RAGAS
                data = {
                    "question": [sample.question],
                    "answer": [sample.answer or ""],
                    "contexts": [sample.contexts],
                    "ground_truth": [sample.ground_truth],
                }
                dataset = Dataset.from_dict(data)

                # Run evaluation
                result = evaluate(dataset, list(self._metrics.values()))

                for key, value in result.items():
                    if isinstance(value, (int, float)):
                        metrics[key] = float(value)
                    elif hasattr(value, 'item'):
                        metrics[key] = float(value.item())

            except Exception as e:
                logger.error("RAGAS evaluation failed", error=str(e))

        # Always compute custom metrics
        custom_metrics = self._compute_custom_metrics(sample)
        metrics.update(custom_metrics)

        return metrics

    def _compute_custom_metrics(self, sample: EvaluationSample) -> dict[str, float]:
        """Compute custom agentic metrics."""
        metrics = {}

        # Answer length
        metrics["answer_length"] = len(sample.answer)

        # Context utilization
        if sample.contexts:
            # How many contexts were used (simple heuristic)
            answer_words = set(sample.answer.lower().split())
            context_words = set(" ".join(sample.contexts).lower().split())
            if context_words:
                metrics["context_utilization"] = len(answer_words & context_words) / len(context_words)
            else:
                metrics["context_utilization"] = 0.0
        else:
            metrics["context_utilization"] = 0.0

        # Ground truth overlap
        if sample.ground_truth and sample.answer:
            gt_words = set(sample.ground_truth.lower().split())
            ans_words = set(sample.answer.lower().split())
            if gt_words:
                metrics["ground_truth_overlap"] = len(gt_words & ans_words) / len(gt_words)
            else:
                metrics["ground_truth_overlap"] = 0.0
        else:
            metrics["ground_truth_overlap"] = 0.0

        return metrics


class AgenticEvaluator:
    """Evaluator for the full agentic pipeline."""

    def __init__(self, ragas_evaluator: Optional[RAGASEvaluator] = None):
        self.ragas_evaluator = ragas_evaluator or RAGASEvaluator()

    async def initialize(self) -> None:
        """Initialize evaluators."""
        await self.ragas_evaluator.initialize()

    async def evaluate_sample(
        self,
        sample: EvaluationSample,
        session_id: Optional[str] = None,
    ) -> EvaluationResult:
        """Evaluate a sample through the full pipeline."""
        start = time.perf_counter()

        # Run through agentic pipeline
        try:
            state = await run_query(
                query=sample.question,
                session_id=session_id,
            )

            sample.answer = state.generated_answer or ""
            sample.contexts = [
                doc.payload.get("content", "")
                for doc in state.graded_documents
            ][:5]  # Limit contexts

        except Exception as e:
            logger.error("Pipeline evaluation failed", error=str(e))
            state = None

        # Evaluate with RAGAS
        metrics = await self.ragas_evaluator.evaluate_sample(sample)

        duration = (time.perf_counter() - start) * 1000

        return EvaluationResult(
            sample=sample,
            metrics=metrics,
            agent_state=state,
            duration_ms=round(duration, 2),
        )

    async def evaluate_dataset(
        self,
        samples: list[EvaluationSample],
        max_concurrent: int = 5,
    ) -> EvaluationReport:
        """Evaluate a dataset of samples."""
        start = time.perf_counter()

        semaphore = asyncio.Semaphore(max_concurrent)

        async def _eval_one(sample: EvaluationSample, idx: int) -> EvaluationResult:
            async with semaphore:
                return await self.evaluate_sample(sample, session_id=f"eval_{idx}")

        # Run evaluations concurrently
        tasks = [_eval_one(s, i) for i, s in enumerate(samples)]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results
        valid_results = []
        failed = 0

        for i, result in enumerate(results):
            if isinstance(result, EvaluationResult):
                valid_results.append(result)
            else:
                failed += 1
                logger.error("Evaluation failed", sample_idx=i, error=str(result))

        # Aggregate metrics
        aggregate = {}
        if valid_results:
            metric_keys = set()
            for r in valid_results:
                metric_keys.update(r.metrics.keys())

            for key in metric_keys:
                values = [r.metrics.get(key, 0) for r in valid_results if key in r.metrics]
                if values:
                    aggregate[key] = sum(values) / len(values)

        total_duration = (time.perf_counter() - start) * 1000

        return EvaluationReport(
            results=valid_results,
            aggregate_metrics=aggregate,
            total_samples=len(samples),
            successful_samples=len(valid_results),
            failed_samples=failed,
            total_duration_ms=round(total_duration, 2),
        )


def load_evaluation_dataset(file_path: str) -> list[EvaluationSample]:
    """Load evaluation dataset from JSON file."""
    import json

    with open(file_path, "r") as f:
        data = json.load(f)

    samples = []
    for item in data:
        samples.append(EvaluationSample(
            question=item.get("question", ""),
            ground_truth=item.get("ground_truth", ""),
            contexts=item.get("contexts", []),
            metadata=item.get("metadata", {}),
        ))

    return samples


def save_evaluation_report(report: EvaluationReport, file_path: str) -> None:
    """Save evaluation report to JSON file."""
    import json

    data = {
        "aggregate_metrics": report.aggregate_metrics,
        "total_samples": report.total_samples,
        "successful_samples": report.successful_samples,
        "failed_samples": report.failed_samples,
        "total_duration_ms": report.total_duration_ms,
        "results": [
            {
                "question": r.sample.question,
                "ground_truth": r.sample.ground_truth,
                "answer": r.sample.answer,
                "metrics": r.metrics,
                "duration_ms": r.duration_ms,
            }
            for r in report.results
        ],
    }

    with open(file_path, "w") as f:
        json.dump(data, f, indent=2)


async def create_evaluator() -> AgenticEvaluator:
    """Factory function to create evaluator."""
    evaluator = AgenticEvaluator()
    await evaluator.initialize()
    return evaluator


__all__ = [
    "EvaluationSample",
    "EvaluationResult",
    "EvaluationReport",
    "RAGASEvaluator",
    "AgenticEvaluator",
    "load_evaluation_dataset",
    "save_evaluation_report",
    "create_evaluator",
]