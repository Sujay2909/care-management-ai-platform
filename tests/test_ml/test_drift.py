"""Tests for the drift detection module."""
from __future__ import annotations

import numpy as np
import pytest

from mlops.monitoring import DriftDetector


def test_psi_identical_distributions():
    detector = DriftDetector()
    data = np.random.normal(0, 1, 1000)
    psi = detector.compute_psi(data, data)
    assert psi < 0.01, "Identical distributions should have near-zero PSI"


def test_psi_shifted_distribution():
    detector = DriftDetector()
    reference = np.random.normal(0, 1, 5000)
    drifted = np.random.normal(3, 1, 5000)  # large shift
    psi = detector.compute_psi(reference, drifted)
    assert psi > DriftDetector.PSI_WARNING, "Large shift should trigger PSI > 0.2"


def test_check_drift_stable():
    detector = DriftDetector(
        reference_stats={"risk_score": {"mean": 0.3, "std": 0.15}}
    )
    current = np.random.normal(0.3, 0.15, 500)
    result = detector.check_drift("risk_score", current)
    assert result["status"] in ("stable", "drift_warning")
    assert result["psi"] is not None


def test_check_drift_no_reference():
    detector = DriftDetector()
    result = detector.check_drift("unknown_feature", np.array([1.0, 2.0, 3.0]))
    assert result["status"] == "no_reference"


def test_check_all_features():
    detector = DriftDetector(
        reference_stats={
            "er_visits_12m": {"mean": 1.2, "std": 0.8},
            "charlson_index": {"mean": 2.5, "std": 1.1},
        }
    )
    current_data = {
        "er_visits_12m": np.random.normal(1.2, 0.8, 500),
        "charlson_index": np.random.normal(2.5, 1.1, 500),
    }
    results = detector.check_all_features(current_data)
    assert len(results) == 2
    for r in results:
        assert "feature" in r
        assert "psi" in r
        assert "status" in r
