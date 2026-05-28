"""
Members API — CRUD + AI risk scoring endpoints.
All endpoints require authentication; PHI access is audit-logged via middleware.
"""
from __future__ import annotations

from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import TokenData, require_role
from app.db.session import get_db
from app.models.members import (
    MemberCreate,
    MemberResponse,
    MemberRiskSummary,
    MemberUpdate,
    RiskLevel,
)
from app.services.member_service import MemberService

router = APIRouter(prefix="/members", tags=["Members"])


@router.get("/", response_model=List[MemberResponse])
async def list_members(
    organization_id: Optional[str] = Query(None),
    risk_level: Optional[RiskLevel] = Query(None),
    is_active: bool = Query(True),
    limit: int = Query(50, le=500),
    offset: int = Query(0),
    db: AsyncSession = Depends(get_db),
    current_user: TokenData = Depends(require_role("care_manager", "admin", "analyst")),
):
    """List members with optional filtering by organization, risk level, and status."""
    service = MemberService(db)
    return await service.list_members(
        organization_id=organization_id or current_user.organization_id,
        risk_level=risk_level,
        is_active=is_active,
        limit=limit,
        offset=offset,
    )


@router.post("/", response_model=MemberResponse, status_code=status.HTTP_201_CREATED)
async def create_member(
    payload: MemberCreate,
    db: AsyncSession = Depends(get_db),
    current_user: TokenData = Depends(require_role("admin")),
):
    """Enroll a new member in the care management platform."""
    service = MemberService(db)
    return await service.create_member(payload)


@router.get("/{member_id}", response_model=MemberResponse)
async def get_member(
    member_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: TokenData = Depends(require_role("care_manager", "admin", "analyst")),
):
    """Retrieve a single member's profile."""
    service = MemberService(db)
    member = await service.get_member(member_id)
    if not member:
        raise HTTPException(status_code=404, detail=f"Member {member_id!r} not found")
    return member


@router.patch("/{member_id}", response_model=MemberResponse)
async def update_member(
    member_id: str,
    payload: MemberUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: TokenData = Depends(require_role("care_manager", "admin")),
):
    """Update member attributes (risk score, conditions, active status)."""
    service = MemberService(db)
    updated = await service.update_member(member_id, payload)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Member {member_id!r} not found")
    return updated


@router.post("/{member_id}/score-risk", response_model=MemberRiskSummary)
async def score_member_risk(
    member_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: TokenData = Depends(require_role("care_manager", "admin")),
):
    """
    Trigger an on-demand AI risk scoring pass for a single member.
    Runs the ensemble risk model (gradient boosting + clinical NLP) and
    persists the updated risk_score / risk_level back to the database.
    """
    service = MemberService(db)
    result = await service.score_member_risk(member_id)
    if not result:
        raise HTTPException(status_code=404, detail=f"Member {member_id!r} not found")
    return result


@router.get("/high-risk/list", response_model=List[MemberRiskSummary])
async def list_high_risk_members(
    organization_id: Optional[str] = Query(None),
    min_risk_score: float = Query(0.75, ge=0.0, le=1.0),
    limit: int = Query(100, le=500),
    db: AsyncSession = Depends(get_db),
    current_user: TokenData = Depends(require_role("care_manager", "admin", "analyst")),
):
    """
    Returns the top high-risk members sorted by descending risk score.
    Designed for the care manager dashboard — powers real-time intervention queues.
    """
    service = MemberService(db)
    return await service.get_high_risk_members(
        organization_id=organization_id or current_user.organization_id,
        min_risk_score=min_risk_score,
        limit=limit,
    )
