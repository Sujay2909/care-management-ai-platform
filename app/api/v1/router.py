"""Aggregate all v1 endpoint routers."""
from fastapi import APIRouter

from app.api.v1.endpoints import analytics, care_management, chat, claims, members

api_router = APIRouter()

api_router.include_router(members.router)
api_router.include_router(claims.router)
api_router.include_router(care_management.router)
api_router.include_router(chat.router)
api_router.include_router(analytics.router)
