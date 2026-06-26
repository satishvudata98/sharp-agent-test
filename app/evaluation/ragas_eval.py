"""RAGAS evaluation harness (text metrics only — CVE-2026-6587 note: MultiModalFaithfulness excluded)."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Text-only RAGAS metrics — safe to use (CVE-2026-6587 only affects MultiModalFaithfulness)
SAFE_METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def run_ragas_eval(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    ground_truths: list[str],
) -> dict[str, Any]:
    """Run RAGAS evaluation with text-only metrics.

    Returns a dict of metric_name -> score.
    """
    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
        from datasets import Dataset

        data = {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
        dataset = Dataset.from_dict(data)
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            batch_size=1,
        )
        scores = result.to_pandas()[SAFE_METRICS].mean().to_dict()
        logger.info("RAGAS scores: %s", scores)
        return scores
    except ImportError:
        logger.warning("ragas or datasets not installed; skipping evaluation")
        return {}
    except Exception as exc:
        logger.error("RAGAS evaluation failed: %s", exc)
        return {"error": str(exc)}
