"""Member business logic and AI risk scoring orchestration."""
from __future__ import annotations

import json
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.models.members import (
    MemberCreate,
    MemberORM,
    MemberResponse,
    MemberRiskSummary,
    MemberUpdate,
    RiskLevel,
)

logger = get_logger(__name__)


def _risk_level_from_score(score: float) -> RiskLevel:
    if score >= 0.85:
        return RiskLevel.CRITICAL
    elif score >= 0.70:
        return RiskLevel.HIGH
    elif score >= 0.45:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


class MemberService:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def list_members(
        self,
        organization_id: Optional[str],
        risk_level: Optional[RiskLevel],
        is_active: bool,
        limit: int,
        offset: int,
    ) -> List[MemberResponse]:
        stmt = select(MemberORM).where(MemberORM.is_active == is_active)
        if organization_id:
            stmt = stmt.where(MemberORM.organization_id == organization_id)
        if risk_level:
            stmt = stmt.where(MemberORM.risk_level == risk_level)
        stmt = stmt.limit(limit).offset(offset)
        result = await self.db.execute(stmt)
        return [MemberResponse.model_validate(r) for r in result.scalars()]

    async def create_member(self, payload: MemberCreate) -> MemberResponse:
        member = MemberORM(
            **payload.model_dump(exclude={"chronic_conditions"}),
            chronic_conditions=json.dumps(payload.chronic_conditions or []),
        )
        self.db.add(member)
        await self.db.flush()
        await self.db.refresh(member)
        logger.info("member_created", member_id=member.member_id)
        return MemberResponse.model_validate(member)

    async def get_member(self, member_id: str) -> Optional[MemberResponse]:
        stmt = select(MemberORM).where(MemberORM.member_id == member_id)
        result = await self.db.execute(stmt)
        member = result.scalar_one_or_none()
        return MemberResponse.model_validate(member) if member else None

    async def update_member(self, member_id: str, payload: MemberUpdate) -> Optional[MemberResponse]:
        stmt = select(MemberORM).where(MemberORM.member_id == member_id)
        result = await self.db.execute(stmt)
        member = result.scalar_one_or_none()
        if not member:
            return None
        updates = payload.model_dump(exclude_unset=True)
        for k, v in updates.items():
            setattr(member, k, v)
        await self.db.flush()
        await self.db.refresh(member)
        return MemberResponse.model_validate(member)

    async def score_member_risk(self, member_id: str) -> Optional[MemberRiskSummary]:
        """
        Invoke the ensemble risk model to score a member.

        In production this calls the deployed SageMaker endpoint or the
        local ONNX-optimized model. Here we demonstrate the service contract.
        """
        from ml.models.risk_model import RiskPredictor  # lazy import

        stmt = select(MemberORM).where(MemberORM.member_id == member_id)
        result = await self.db.execute(stmt)
        member = result.scalar_one_or_none()
        if not member:
            return None

        predictor = RiskPredictor()
        prediction = await predictor.predict(member)

        # Persist updated risk info
        member.risk_score = prediction["risk_score"]
        member.risk_level = _risk_level_from_score(prediction["risk_score"])
        await self.db.flush()

        logger.info(
            "member_risk_scored",
            member_id=member_id,
            risk_score=prediction["risk_score"],
            risk_level=member.risk_level,
        )

        return MemberRiskSummary(
            member_id=member_id,
            risk_score=prediction["risk_score"],
            risk_level=member.risk_level,
            top_risk_factors=prediction.get("top_factors", []),
            recommended_interventions=prediction.get("interventions", []),
            care_gap_count=prediction.get("care_gap_count", 0),
            predicted_admits_next_90d=prediction.get("predicted_admits", 0.0),
        )

    async def get_high_risk_members(
        self,
        organization_id: Optional[str],
        min_risk_score: float,
        limit: int,
    ) -> List[MemberRiskSummary]:
        stmt = (
            select(MemberORM)
            .where(
                MemberORM.is_active == True,
                MemberORM.risk_score >= min_risk_score,
            )
            .order_by(MemberORM.risk_score.desc())
            .limit(limit)
        )
        if organization_id:
            stmt = stmt.where(MemberORM.organization_id == organization_id)
        result = await self.db.execute(stmt)
        members = result.scalars().all()
        return [
            MemberRiskSummary(
                member_id=m.member_id,
                risk_score=m.risk_score,
                risk_level=m.risk_level,
            )
            for m in members
        ]
