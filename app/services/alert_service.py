"""Care alert business logic and predictive alert generation."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.models.care_alerts import (
    AlertAcknowledgeRequest,
    AlertResolveRequest,
    AlertSeverity,
    AlertStatus,
    AlertType,
    CareAlertCreate,
    CareAlertORM,
    CareAlertResponse,
)

logger = get_logger(__name__)


class AlertService:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def list_alerts(
        self,
        organization_id: Optional[str],
        member_id: Optional[str],
        alert_type: Optional[AlertType],
        severity: Optional[AlertSeverity],
        status: Optional[AlertStatus],
        assigned_to: Optional[str],
        limit: int,
        offset: int,
    ) -> List[CareAlertResponse]:
        stmt = select(CareAlertORM)
        if organization_id:
            stmt = stmt.where(CareAlertORM.organization_id == organization_id)
        if member_id:
            stmt = stmt.where(CareAlertORM.member_id == member_id)
        if alert_type:
            stmt = stmt.where(CareAlertORM.alert_type == alert_type)
        if severity:
            stmt = stmt.where(CareAlertORM.severity == severity)
        if status:
            stmt = stmt.where(CareAlertORM.status == status)
        if assigned_to:
            stmt = stmt.where(CareAlertORM.assigned_care_manager == assigned_to)
        stmt = stmt.order_by(CareAlertORM.created_at.desc()).limit(limit).offset(offset)
        result = await self.db.execute(stmt)
        return [CareAlertResponse.model_validate(a) for a in result.scalars()]

    async def create_alert(self, payload: CareAlertCreate) -> CareAlertResponse:
        alert = CareAlertORM(
            alert_id=f"ALT-{uuid.uuid4().hex[:10].upper()}",
            **payload.model_dump(),
        )
        self.db.add(alert)
        await self.db.flush()
        await self.db.refresh(alert)
        logger.info("care_alert_created", alert_id=alert.alert_id, member_id=alert.member_id)
        return CareAlertResponse.model_validate(alert)

    async def get_alert(self, alert_id: str) -> Optional[CareAlertResponse]:
        stmt = select(CareAlertORM).where(CareAlertORM.alert_id == alert_id)
        result = await self.db.execute(stmt)
        alert = result.scalar_one_or_none()
        return CareAlertResponse.model_validate(alert) if alert else None

    async def acknowledge_alert(
        self, alert_id: str, payload: AlertAcknowledgeRequest
    ) -> Optional[CareAlertResponse]:
        stmt = select(CareAlertORM).where(CareAlertORM.alert_id == alert_id)
        result = await self.db.execute(stmt)
        alert = result.scalar_one_or_none()
        if not alert:
            return None
        alert.status = AlertStatus.ACKNOWLEDGED
        alert.assigned_care_manager = payload.care_manager_id
        alert.acknowledged_at = datetime.now(timezone.utc)
        if payload.notes:
            alert.description = (alert.description or "") + f"\n[ACK] {payload.notes}"
        await self.db.flush()
        await self.db.refresh(alert)
        return CareAlertResponse.model_validate(alert)

    async def resolve_alert(
        self, alert_id: str, payload: AlertResolveRequest
    ) -> Optional[CareAlertResponse]:
        stmt = select(CareAlertORM).where(CareAlertORM.alert_id == alert_id)
        result = await self.db.execute(stmt)
        alert = result.scalar_one_or_none()
        if not alert:
            return None
        alert.status = AlertStatus.RESOLVED
        alert.resolved_at = datetime.now(timezone.utc)
        alert.description = (
            (alert.description or "") + f"\n[RESOLVED] {payload.resolution_notes}"
        )
        await self.db.flush()
        await self.db.refresh(alert)
        logger.info("care_alert_resolved", alert_id=alert_id)
        return CareAlertResponse.model_validate(alert)

    async def generate_alerts_for_member(self, member_id: str) -> List[CareAlertResponse]:
        """
        Run the predictive alert generation pipeline for a specific member.
        Evaluates:
          - Care gaps (missed preventive services)
          - High-risk admission prediction
          - Medication adherence signals
          - Utilization spikes
        """
        from ml.models.risk_model import RiskPredictor  # lazy import

        predictor = RiskPredictor()
        signals = await predictor.get_alert_signals(member_id)

        new_alerts: List[CareAlertResponse] = []
        for signal in signals:
            payload = CareAlertCreate(
                member_id=member_id,
                organization_id=signal["organization_id"],
                alert_type=AlertType(signal["alert_type"]),
                severity=AlertSeverity(signal["severity"]),
                title=signal["title"],
                description=signal.get("description"),
                recommended_action=signal.get("recommended_action"),
                confidence_score=signal.get("confidence", 0.0),
            )
            alert = await self.create_alert(payload)
            new_alerts.append(alert)

        logger.info("alerts_generated", member_id=member_id, count=len(new_alerts))
        return new_alerts
