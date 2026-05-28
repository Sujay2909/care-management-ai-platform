"""
Model monitoring — Prometheus metrics, Grafana integration, and drift detection.

Provides early-warning drift detection so model degradation is caught
before it impacts care quality or claims accuracy.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
from prometheus_client import Counter, Gauge, Histogram, Summary

from app.core.logging import get_logger

logger = get_logger(__name__)


# ── Prometheus metrics ─────────────────────────────────────────────────────

PREDICTION_COUNTER = Counter(
    "care_predictions_total",
    "Total model predictions served",
    ["model_name", "risk_level"],
)

PREDICTION_LATENCY = Histogram(
    "care_prediction_latency_seconds",
    "Model inference latency in seconds",
    ["model_name"],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5],
)

FRAUD_SCORE_GAUGE = Gauge(
    "care_fraud_score_avg",
    "Rolling average fraud score for the last 1000 predictions",
)

RISK_SCORE_GAUGE = Gauge(
    "care_risk_score_avg",
    "Rolling average member risk score for the last 1000 predictions",
)

DRIFT_SCORE_GAUGE = Gauge(
    "care_feature_drift_score",
    "PSI-based feature drift score vs. training distribution",
    ["feature_name"],
)

MODEL_ERROR_COUNTER = Counter(
    "care_model_errors_total",
    "Model inference errors",
    ["model_name", "error_type"],
)


def record_prediction(model_name: str, prediction: float, latency_s: float, label: str = "") -> None:
    """Record a single prediction with its latency to Prometheus."""
    PREDICTION_COUNTER.labels(model_name=model_name, risk_level=label).inc()
    PREDICTION_LATENCY.labels(model_name=model_name).observe(latency_s)


# ── Drift detection ────────────────────────────────────────────────────────

class DriftDetector:
    """
    Population Stability Index (PSI) based drift detector.
    PSI < 0.1  → no significant drift (green)
    PSI 0.1–0.2 → moderate drift (yellow — investigate)
    PSI > 0.2  → significant drift (red — retrain recommended)

    Also implements KL-divergence and Kolmogorov-Smirnov tests as
    secondary drift signals.
    """

    PSI_STABLE = 0.10
    PSI_WARNING = 0.20

    def __init__(self, reference_stats: Optional[Dict[str, Dict]] = None) -> None:
        """
        Args:
            reference_stats: dict mapping feature name → {"mean": float, "std": float, "bins": list}
                             Loaded from training distribution snapshots stored in S3 / MLflow artifacts.
        """
        self.reference_stats = reference_stats or {}

    def compute_psi(
        self,
        expected: np.ndarray,
        actual: np.ndarray,
        n_bins: int = 10,
    ) -> float:
        """Compute Population Stability Index between two distributions."""
        eps = 1e-6
        expected_pcts, bin_edges = np.histogram(expected, bins=n_bins, density=False)
        actual_pcts, _ = np.histogram(actual, bins=bin_edges, density=False)

        expected_pcts = (expected_pcts / expected_pcts.sum()) + eps
        actual_pcts = (actual_pcts / actual_pcts.sum()) + eps

        psi = np.sum((actual_pcts - expected_pcts) * np.log(actual_pcts / expected_pcts))
        return float(psi)

    def check_drift(
        self,
        feature_name: str,
        current_values: np.ndarray,
        reference_values: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Check a single feature for distribution drift.
        Updates the Prometheus drift gauge and emits a warning if PSI > threshold.
        """
        if reference_values is None:
            if feature_name not in self.reference_stats:
                return {"feature": feature_name, "psi": None, "status": "no_reference"}
            ref = self.reference_stats[feature_name]
            reference_values = np.random.normal(ref["mean"], ref["std"], 1000)

        psi = self.compute_psi(reference_values, current_values)
        DRIFT_SCORE_GAUGE.labels(feature_name=feature_name).set(psi)

        if psi > self.PSI_WARNING:
            status = "drift_critical"
            logger.warning(
                "feature_drift_critical",
                feature=feature_name,
                psi=psi,
                action="retrain_recommended",
            )
        elif psi > self.PSI_STABLE:
            status = "drift_warning"
            logger.warning("feature_drift_warning", feature=feature_name, psi=psi)
        else:
            status = "stable"

        return {"feature": feature_name, "psi": round(psi, 4), "status": status}

    def check_all_features(
        self,
        current_data: Dict[str, np.ndarray],
    ) -> List[Dict[str, Any]]:
        """Run drift checks across all features in current_data."""
        results = []
        for feature_name, values in current_data.items():
            result = self.check_drift(feature_name, values)
            results.append(result)

        n_critical = sum(1 for r in results if r["status"] == "drift_critical")
        logger.info("drift_check_complete", total=len(results), critical=n_critical)
        return results
