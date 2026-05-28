"""
Claims API — submission, AI-powered review, adjudication, and fraud detection.
"""
from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import TokenData, require_role
from app.db.session import get_db
from app.models.claims import (
    ClaimCreate,
    ClaimResponse,
    ClaimReviewResult,
    ClaimStatus,
    ClaimUpdate,
    FraudRisk,
)
from app.services.claims_service import ClaimsService

router = APIRouter(prefix="/claims", tags=["Claims"])


@router.get("/", response_model=List[ClaimResponse])
async def list_claims(
    organization_id: Optional[str] = Query(None),
    member_id: Optional[str] = Query(None),
    status: Optional[ClaimStatus] = Query(None),
    fraud_risk: Optional[FraudRisk] = Query(None),
    limit: int = Query(50, le=500),
    offset: int = Query(0),
    db: AsyncSession = Depends(get_db),
    current_user: TokenData = Depends(require_role("claims_reviewer", "admin", "analyst")),
):
    """List claims with filtering by member, status, or fraud risk level."""
    service = ClaimsService(db)
    return await service.list_claims(
        organization_id=organization_id or current_user.organization_id,
        member_id=member_id,
        status=status,
        fraud_risk=fraud_risk,
        limit=limit,
        offset=offset,
    )


@router.post("/", response_model=ClaimResponse, status_code=status.HTTP_201_CREATED)
async def submit_claim(
    payload: ClaimCreate,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    current_user: TokenData = Depends(require_role("provider", "admin")),
):
    """
    Submit a new claim. Enqueues an async AI review task immediately after creation
    to populate fraud_score and recommended adjudication action.
    """
    service = ClaimsService(db)
    claim = await service.create_claim(payload)
    # Kick off background AI review without blocking the response
    background_tasks.add_task(service.ai_review_claim, claim.claim_id)
    return claim


@router.get("/{claim_id}", response_model=ClaimResponse)
async def get_claim(
    claim_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: TokenData = Depends(require_role("claims_reviewer", "admin", "analyst")),
):
    service = ClaimsService(db)
    claim = await service.get_claim(claim_id)
    if not claim:
        raise HTTPException(status_code=404, detail=f"Claim {claim_id!r} not found")
    return claim


@router.patch("/{claim_id}", response_model=ClaimResponse)
async def update_claim(
    claim_id: str,
    payload: ClaimUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: TokenData = Depends(require_role("claims_reviewer", "admin")),
):
    """Update claim status, adjudication amounts, or review notes."""
    service = ClaimsService(db)
    updated = await service.update_claim(claim_id, payload)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Claim {claim_id!r} not found")
    return updated


@router.post("/{claim_id}/review", response_model=ClaimReviewResult)
async def ai_review_claim(
    claim_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: TokenData = Depends(require_role("claims_reviewer", "admin")),
):
    """
    Trigger synchronous AI review of a claim.
    Runs the fraud detection model + policy compliance check and returns
    a detailed ClaimReviewResult with flags, confidence, and recommended action.
    """
    service = ClaimsService(db)
    result = await service.ai_review_claim(claim_id)
    if not result:
        raise HTTPException(status_code=404, detail=f"Claim {claim_id!r} not found")
    return result


@router.get("/analytics/fraud-summary")
async def fraud_summary(
    organization_id: Optional[str] = Query(None),
    days: int = Query(30, ge=1, le=365),
    db: AsyncSession = Depends(get_db),
    current_user: TokenData = Depends(require_role("admin", "analyst")),
):
    """
    Aggregated fraud risk summary for the last N days.
    Returns counts and dollar exposure by risk tier — used to populate Power BI dashboards.
    """
    service = ClaimsService(db)
    return await service.fraud_summary(
        organization_id=organization_id or current_user.organization_id,
        days=days,
    )
