"""
MLflow experiment tracking and model registry integration.

All model training runs are tracked with:
  - Hyperparameters and data versions
  - Evaluation metrics (AUC, precision, recall, BLEU, ROUGE)
  - Artifacts (model files, confusion matrices, SHAP plots)
  - Registered models with staging/production transitions
"""
from __future__ import annotations

import functools
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Optional

import mlflow
import mlflow.sklearn

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def setup_mlflow() -> None:
    """Configure MLflow tracking URI and default experiment."""
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
    logger.info("mlflow_configured", uri=settings.MLFLOW_TRACKING_URI)


@contextmanager
def track_experiment(run_name: str, tags: Optional[Dict[str, str]] = None):
    """Context manager — wraps a training/eval run with MLflow tracking."""
    setup_mlflow()
    with mlflow.start_run(run_name=run_name, tags=tags or {}) as run:
        start = time.time()
        logger.info("experiment_started", run_name=run_name, run_id=run.info.run_id)
        try:
            yield run
        except Exception as exc:
            mlflow.set_tag("status", "failed")
            mlflow.set_tag("error", str(exc))
            logger.error("experiment_failed", run_id=run.info.run_id, error=str(exc))
            raise
        else:
            elapsed = round(time.time() - start, 2)
            mlflow.log_metric("training_duration_seconds", elapsed)
            mlflow.set_tag("status", "completed")
            logger.info(
                "experiment_completed",
                run_id=run.info.run_id,
                duration_s=elapsed,
            )


def log_classification_metrics(
    y_true,
    y_pred_proba,
    threshold: float = 0.5,
    prefix: str = "",
) -> Dict[str, float]:
    """Compute and log standard binary classification metrics to MLflow."""
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    import numpy as np

    y_pred = (y_pred_proba >= threshold).astype(int)
    metrics = {
        f"{prefix}auc_roc": roc_auc_score(y_true, y_pred_proba),
        f"{prefix}avg_precision": average_precision_score(y_true, y_pred_proba),
        f"{prefix}precision": precision_score(y_true, y_pred, zero_division=0),
        f"{prefix}recall": recall_score(y_true, y_pred, zero_division=0),
        f"{prefix}f1": f1_score(y_true, y_pred, zero_division=0),
    }
    mlflow.log_metrics(metrics)
    logger.info("metrics_logged", **metrics)
    return metrics


def log_nlp_metrics(
    references: list[str],
    hypotheses: list[str],
    prefix: str = "nlp_",
) -> Dict[str, float]:
    """Log BLEU and ROUGE scores for NLP model evaluation."""
    from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
    from rouge_score import rouge_scorer

    # BLEU
    refs_tokenized = [[r.split() for r in references]]
    hyps_tokenized = [h.split() for h in hypotheses]
    bleu = corpus_bleu(
        refs_tokenized,
        hyps_tokenized,
        smoothing_function=SmoothingFunction().method1,
    )

    # ROUGE-L
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_scores = [
        scorer.score(ref, hyp)["rougeL"].fmeasure
        for ref, hyp in zip(references, hypotheses)
    ]
    rouge_l = sum(rouge_scores) / len(rouge_scores) if rouge_scores else 0.0

    metrics = {
        f"{prefix}bleu": round(bleu, 4),
        f"{prefix}rouge_l": round(rouge_l, 4),
    }
    mlflow.log_metrics(metrics)
    logger.info("nlp_metrics_logged", **metrics)
    return metrics


def register_model(
    run_id: str,
    model_uri: str,
    model_name: str,
    promote_to: Optional[str] = None,
) -> str:
    """
    Register a trained model in the MLflow Model Registry.

    Args:
        run_id: MLflow run ID that produced the model
        model_uri: Artifact URI (e.g., "runs:/<run_id>/model")
        model_name: Registry name
        promote_to: If "Staging" or "Production", transition immediately

    Returns:
        Registered model version string
    """
    client = mlflow.tracking.MlflowClient()
    result = mlflow.register_model(model_uri, model_name)
    version = result.version

    if promote_to:
        client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage=promote_to,
            archive_existing_versions=(promote_to == "Production"),
        )
        logger.info("model_promoted", model=model_name, version=version, stage=promote_to)

    return version
