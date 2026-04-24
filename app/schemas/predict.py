"""Request/response schemas for behavioral analysis endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AnalyzeTransactionRequest(BaseModel):
    """Incoming transaction payload for real-time behavioral analysis."""

    user_id: int = Field(..., ge=1)
    amount: float = Field(..., gt=0)
    category: str = Field(..., min_length=1)

    merchant: Optional[str] = Field(default="unknown")
    description: Optional[str] = Field(default=None)
    payment_method: Optional[str] = Field(default="credit_card")
    location: Optional[str] = Field(default="unknown")

    transaction_date: Optional[datetime] = Field(default=None)
    is_recurring: bool = Field(default=False)
    is_essential: Optional[bool] = Field(default=None)

    # Optional profile hints from frontend; user profile from DB remains source of truth.
    age_group: Optional[str] = Field(default=None)
    income_level: Optional[str] = Field(default=None)
    risk_tolerance: Optional[str] = Field(default=None)


class BehavioralReport(BaseModel):
    """Compact report consumed by frontend and coaching layer."""

    risk_score: float = Field(..., ge=0.0, le=1.0)
    momentum: float = Field(..., ge=-1.0, le=1.0)
    momentum_vector: List[float] = Field(default_factory=list)
    primary_bias: str
    persona: str
    is_spiral: bool


class CoachingResponse(BaseModel):
    """Coach output plus metadata for reliability/debug."""

    tone: str
    nudge: str
    insight: Optional[str] = None
    friction_required: bool = False
    friction_cta: Optional[str] = None
    used_fallback: bool


class AnalyzeTransactionResponse(BaseModel):
    """Top-level analyze endpoint contract."""

    behavioral_report: BehavioralReport
    raw_ml_data: Dict[str, Any]
    coaching: CoachingResponse


class SaveTransactionResponse(BaseModel):
    """Response contract for save-only transaction workflow."""

    user_id: int
    transaction_id: int
    message: str


class WaitChallengeRequest(BaseModel):
    """Request to start a wait-24-hours intervention challenge."""

    user_id: int = Field(..., ge=1)
    transaction_id: int = Field(..., ge=1)


class WaitChallengeResponse(BaseModel):
    """Challenge lifecycle response payload."""

    challenge_id: int
    user_id: int
    transaction_id: int
    status: str
    expires_at: datetime
    discipline_bonus: int
    message: str
