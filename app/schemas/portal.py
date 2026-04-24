"""Schemas for login, history and personalized reporting."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class SignupRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    email: Optional[str] = Field(default=None)
    full_name: Optional[str] = Field(default=None, max_length=100)
    monthly_income: Optional[float] = Field(default=None, ge=0)
    monthly_budget: Optional[float] = Field(default=None, ge=0)
    risk_tolerance: Optional[str] = Field(default=None)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    email: Optional[str] = Field(default=None)


class LoginResponse(BaseModel):
    user_id: int
    username: str
    email: str
    full_name: Optional[str]
    monthly_income: float
    monthly_budget: float
    risk_tolerance: str
    message: str


class TransactionHistoryItem(BaseModel):
    id: int
    amount: float
    category: str
    merchant: Optional[str]
    payment_method: Optional[str]
    location: Optional[str]
    transaction_date: datetime
    is_recurring: bool
    is_essential: bool
    is_anomaly: bool
    bias_detected: Optional[str] = None


class TransactionHistoryResponse(BaseModel):
    user_id: int
    total_returned: int
    transactions: List[TransactionHistoryItem]


class ClearHistoryResponse(BaseModel):
    user_id: int
    deleted_transactions: int
    deleted_related_records: int
    details: Dict[str, int]
    message: str


class DeleteHistoryItemResponse(BaseModel):
    user_id: int
    transaction_id: int
    deleted_related_records: int
    details: Dict[str, int]
    message: str


class PersonalizedSummary(BaseModel):
    total_transactions: int
    total_spend: float
    average_transaction: float
    essential_ratio: float
    impulse_ratio: float
    recent_30d_spend: float
    average_risk_last10: float
    risk_trend: str
    dominant_bias: str
    top_categories: List[str]
    last_persona: str


class PersonalizedReportResponse(BaseModel):
    user_id: int
    summary: PersonalizedSummary
    general_nudge: str
    used_fallback: bool
