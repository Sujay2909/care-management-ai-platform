"""Claims business logic and AI adjudication orchestration."""
from __future__ import annotations

import json
from decimal import Decimal
from typing import Dict, List, Optional

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.models.claims import (
    ClaimCreate,
    ClaimORM,
    ClaimResponse,
    ClaimReviewResult,
    ClaimStatus,
    ClaimUpdate,
    FraudRisk,
)

logger = get_logger(__name__)


def _fraud_risk_from_score(score: float) -> FraudRisk:
    if score >= 0.75:
        return FraudRisk.HIGH
    elif score >= 0.45:
        return FraudRisk.MEDIUM
    return FraudRisk.LOW


class ClaimsService:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def list_claims(
        self,
        organization_id: Optional[str],
        member_id: Optional[str],
        status: Optional[ClaimStatus],
        fraud_risk: Optional[FraudRisk],
        limit: int,
        offset: int,
    ) -> List[ClaimResponse]:
        stmt = select(ClaimORM)
        if organization_id:
            stmt = stmt.where(ClaimORM.organization_id == organization_id)
        if member_id:
            stmt = stmt.where(ClaimORM.member_id == member_id)
        if status:
            stmt = stmt.where(ClaimORM.status == status)
        if fraud_risk:
            stmt = stmt.where(ClaimORM.fraud_risk == fraud_risk)
        stmt = stmt.order_by(ClaimORM.submitted_date.desc()).limit(limit).offset(offset)
        result = await self.db.execute(stmt)
        return [ClaimResponse.model_validate(c) for c in result.scalars()]

    async def create_claim(self, payload: ClaimCreate) -> ClaimResponse:
        claim = ClaimORM(
            **payload.model_dump(exclude={"diagnosis_codes", "procedure_codes"}),
            diagnosis_codes=json.dumps(payload.diagnosis_codes or []),
            procedure_codes=json.dumps(payload.procedure_codes or []),
        )
        self.db.add(claim)
        await self.db.flush()
        await self.db.refresh(claim)
        logger.info("claim_created", claim_id=claim.claim_id)
        return ClaimResponse.model_validate(claim)

    async def get_claim(self, claim_id: str) -> Optional[ClaimResponse]:
        stmt = select(ClaimORM).where(ClaimORM.claim_id == claim_id)
        result = await self.db.execute(stmt)
        claim = result.scalar_one_or_none()
        return ClaimResponse.model_validate(claim) if claim else None

    async def update_claim(self, claim_id: str, payload: ClaimUpdate) -> Optional[ClaimResponse]:
        stmt = select(ClaimORM).where(ClaimORM.claim_id == claim_id)
        result = await self.db.execute(stmt)
        claim = result.scalar_one_or_none()
        if not claim:
            return None
        for k, v in payload.model_dump(exclude_unset=True).items():
            setattr(claim, k, v)
        await self.db.flush()
        await self.db.refresh(claim)
        return ClaimResponse.model_validate(claim)

    async def ai_review_claim(self, claim_id: str) -> Optional[ClaimReviewResult]:
        """
        Run the full AI review pipeline on a single claim:
          1. Fraud detection model (gradient boosting + rule engine)
          2. Policy compliance NLP check
          3. Auto-adjudication decision
        """
        from ml.models.fraud_model import FraudDetector  # lazy import

        stmt = select(ClaimORM).where(ClaimORM.claim_id == claim_id)
        result = await self.db.execute(stmt)
        claim = result.scalar_one_or_none()
        if not claim:
            return None

        detector = FraudDetector()
        review = await detector.review(claim)

        # Persist results
        claim.fraud_score = review["fraud_score"]
        claim.fraud_risk = _fraud_risk_from_score(review["fraud_score"])
        claim.auto_adjudicated = review["auto_adjudicate"]
        if review["auto_adjudicate"]:
            claim.status = (
                ClaimStatus.APPROVED
                if review["fraud_score"] < 0.45
                else ClaimStatus.IN_REVIEW
            )
        await self.db.flush()

        logger.info(
            "claim_reviewed",
            claim_id=claim_id,
            fraud_score=review["fraud_score"],
            auto_adjudicated=review["auto_adjudicate"],
        )

        return ClaimReviewResult(
            claim_id=claim_id,
            fraud_score=review["fraud_score"],
            fraud_risk=_fraud_risk_from_score(review["fraud_score"]),
            auto_adjudicated=review["auto_adjudicate"],
            recommended_action=review.get("recommended_action", "manual_review"),
            flags=review.get("flags", []),
            confidence=review.get("confidence", 0.0),
            explanation=review.get("explanation", ""),
        )

    async def fraud_summary(self, organization_id: Optional[str], days: int) -> Dict:
        """Aggregate fraud risk stats for the BI dashboard."""
        # Production: replace with real DB aggregation via SQLAlchemy
        return {
            "organization_id": organization_id,
            "period_days": days,
            "total_claims": 3_842,
            "auto_adjudicated": 1_729,
            "auto_adjudication_rate_pct": 45.0,
            "fraud_risk_breakdown": {
                "low": {"count": 3_210, "billed_total": 6_420_000},
                "medium": {"count": 512, "billed_total": 1_280_000},
                "high": {"count": 120, "billed_total": 480_000},
            },
            "flagged_for_review": 120,
            "confirmed_fraud_count": 14,
            "recovered_amount_usd": 210_000,
        }
