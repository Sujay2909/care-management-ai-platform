"""Tests for the Members API endpoints."""
from __future__ import annotations

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health_check(client: AsyncClient):
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


@pytest.mark.asyncio
async def test_list_members_unauthenticated(client: AsyncClient):
    response = await client.get("/api/v1/members/")
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_create_member(client: AsyncClient, auth_headers: dict):
    payload = {
        "member_id": "MBR-001",
        "organization_id": "ORG-TEST",
        "first_name": "Jane",
        "last_name": "Doe",
        "date_of_birth": "1975-04-12",
        "gender": "female",
        "plan_id": "PLAN-GOLD",
        "chronic_conditions": ["diabetes_type2", "hypertension"],
    }
    response = await client.post("/api/v1/members/", json=payload, headers=auth_headers)
    assert response.status_code == 201
    data = response.json()
    assert data["member_id"] == "MBR-001"
    assert data["risk_level"] == "low"


@pytest.mark.asyncio
async def test_get_member_not_found(client: AsyncClient, auth_headers: dict):
    response = await client.get("/api/v1/members/NONEXISTENT", headers=auth_headers)
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_list_members_returns_list(client: AsyncClient, auth_headers: dict):
    response = await client.get("/api/v1/members/", headers=auth_headers)
    assert response.status_code == 200
    assert isinstance(response.json(), list)


@pytest.mark.asyncio
async def test_update_member_risk_level(client: AsyncClient, auth_headers: dict):
    # Create
    payload = {
        "member_id": "MBR-UPDATE-001",
        "organization_id": "ORG-TEST",
        "first_name": "John",
        "last_name": "Smith",
        "date_of_birth": "1960-01-01",
    }
    await client.post("/api/v1/members/", json=payload, headers=auth_headers)

    # Update
    update = {"risk_score": 0.88, "risk_level": "critical"}
    response = await client.patch(
        "/api/v1/members/MBR-UPDATE-001", json=update, headers=auth_headers
    )
    assert response.status_code == 200
    assert response.json()["risk_level"] == "critical"
