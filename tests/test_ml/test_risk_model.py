"""Tests for the risk prediction model."""
from __future__ import annotations

import pytest
import numpy as np

from ml.models.risk_model import RiskPredictor, _risk_level_from_score, FEATURE_COLUMNS


class MockMemberORM:
    """Minimal member ORM stub for testing."""
    member_id = "TEST-001"
    risk_score = 0.5


def test_risk_level_boundaries():
    assert _risk_level_from_score(0.0).value == "low"
    assert _risk_level_from_score(0.44).value == "low"
    assert _risk_level_from_score(0.45).value == "medium"
    assert _risk_level_from_score(0.69).value == "medium"
    assert _risk_level_from_score(0.70).value == "high"
    assert _risk_level_from_score(0.84).value == "high"
    assert _risk_level_from_score(0.85).value == "critical"
    assert _risk_level_from_score(1.0).value == "critical"


def test_feature_columns_defined():
    assert len(FEATURE_COLUMNS) > 0
    assert "er_visits_12m" in FEATURE_COLUMNS
    assert "charlson_index" in FEATURE_COLUMNS


@pytest.mark.asyncio
async def test_predictor_returns_valid_score():
    predictor = RiskPredictor(use_onnx=False)
    member = MockMemberORM()
    result = await predictor.predict(member)

    assert "risk_score" in result
    assert 0.0 <= result["risk_score"] <= 1.0
    assert isinstance(result["top_factors"], list)
    assert isinstance(result["interventions"], list)
    assert result["care_gap_count"] >= 0


@pytest.mark.asyncio
async def test_predictor_high_risk_gets_interventions():
    predictor = RiskPredictor(use_onnx=False)
    member = MockMemberORM()
    member.risk_score = 0.9
    result = await predictor.predict(member)
    # High risk members should always get interventions
    assert len(result["interventions"]) > 0


def test_recommend_interventions_high_risk():
    interventions = RiskPredictor._recommend_interventions(0.85, ["er_visits_12m"])
    assert any("Complex Care" in i or "care team" in i.lower() for i in interventions)
    assert any("ER" in i or "diversion" in i.lower() for i in interventions)


@pytest.mark.asyncio
async def test_alert_signals_structure():
    predictor = RiskPredictor(use_onnx=False)
    signals = await predictor.get_alert_signals("MBR-TEST-999")
    assert isinstance(signals, list)
    if signals:
        signal = signals[0]
        assert "alert_type" in signal
        assert "severity" in signal
        assert "title" in signal
