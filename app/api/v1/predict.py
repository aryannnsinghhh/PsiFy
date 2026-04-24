"""Prediction API endpoints for behavioral analysis."""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException, Query
from loguru import logger
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Transaction, User
from app.schemas import (
    AnalyzeTransactionRequest,
    AnalyzeTransactionResponse,
    SaveTransactionResponse,
    WaitChallengeRequest,
    WaitChallengeResponse,
)
from app.services import FrictionChallengeService, GeminiCoach, HybridInferenceEngine

router = APIRouter(prefix="/api/v1/predict", tags=["Predict"])


ESSENTIAL_CATEGORIES = {
    "groceries",
    "rent",
    "utilities",
    "healthcare",
    "transportation",
    "insurance",
    "education",
    "medical",
}


def _infer_is_essential(category: str) -> bool:
    return (category or "").strip().lower() in ESSENTIAL_CATEGORIES


@lru_cache(maxsize=1)
def get_inference_engine() -> HybridInferenceEngine:
    return HybridInferenceEngine()


@lru_cache(maxsize=1)
def get_gemini_coach() -> GeminiCoach:
    return GeminiCoach()


@lru_cache(maxsize=1)
def get_challenge_service() -> FrictionChallengeService:
    return FrictionChallengeService()


@router.post("/save", response_model=SaveTransactionResponse)
def save_transaction(
    payload: AnalyzeTransactionRequest,
    db: Session = Depends(get_db),
) -> SaveTransactionResponse:
    """Save transaction only (no ML analysis)."""
    user = db.query(User).filter(User.id == payload.user_id).first()
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")

    category = (payload.category or "other").strip().lower()
    is_essential = payload.is_essential
    if is_essential is None:
        is_essential = _infer_is_essential(category)

    tx = Transaction(
        user_id=payload.user_id,
        amount=float(payload.amount),
        category=category,
        subcategory=None,
        merchant=payload.merchant or "unknown",
        description=payload.description,
        payment_method=payload.payment_method or "credit_card",
        location=payload.location or "unknown",
        transaction_date=payload.transaction_date or datetime.utcnow(),
        is_recurring=bool(payload.is_recurring),
        is_essential=bool(is_essential),
        is_anomaly=False,
    )
    db.add(tx)
    db.commit()
    db.refresh(tx)

    return SaveTransactionResponse(
        user_id=payload.user_id,
        transaction_id=int(tx.id),
        message="Transaction saved.",
    )


@router.post("/analyze", response_model=AnalyzeTransactionResponse)
def analyze_transaction(
    payload: AnalyzeTransactionRequest,
    persist: bool = Query(default=True),
    dedupe_latest_match: bool = Query(default=False),
    lookback_days: int = Query(default=7, ge=1, le=365),
    history_limit: int = Query(default=2000, ge=1, le=2000),
    source_transaction_id: int | None = Query(default=None, ge=1),
    db: Session = Depends(get_db),
) -> AnalyzeTransactionResponse:
    """Run full behavior analysis and return ML data + coaching nudge."""
    try:
        inference = get_inference_engine()
        coach = get_gemini_coach()

        result = inference.analyze(
            payload=payload,
            db=db,
            persist=persist,
            dedupe_latest_match=dedupe_latest_match,
            lookback_days=lookback_days,
            history_limit=history_limit,
            source_transaction_id=source_transaction_id,
        )
        report = result["behavioral_report"]
        raw_ml_data = result["raw_ml_data"]

        coaching = coach.generate_nudge(report, raw_ml_data)
        insight = coach.generate_psychological_insight(
            report,
            raw_ml_data,
            {
                "merchant": payload.merchant,
                "category": payload.category,
                "hour": (payload.transaction_date or datetime.utcnow()).hour,
            },
        )
        coaching["insight"] = insight.get("insight")

        inference.store_nudge(
            db=db,
            user_id=payload.user_id,
            nudge_text=coaching.get("nudge", ""),
            tone=coaching.get("tone", "reinforcing"),
            risk_score=float(report.risk_score),
            source="quick" if persist else "preview",
            link_latest_bias=persist,
        )

        return AnalyzeTransactionResponse(
            behavioral_report=report,
            raw_ml_data=raw_ml_data,
            coaching=coaching,
        )
    except Exception as exc:
        logger.exception(f"Behavior analysis failed: {exc}")
        raise HTTPException(status_code=500, detail="Behavior analysis failed") from exc


@router.post("/challenges/wait-24h", response_model=WaitChallengeResponse)
def wait_24h_challenge(
    payload: WaitChallengeRequest,
    db: Session = Depends(get_db),
) -> WaitChallengeResponse:
    """Create (or return existing) wait-24-hours intervention challenge."""
    service = get_challenge_service()

    # Evaluate due challenges first so rewards are applied regularly.
    service.evaluate_pending_challenges(db, user_id=payload.user_id)

    try:
        challenge = service.create_wait_24h_challenge(
            db=db,
            user_id=payload.user_id,
            transaction_id=payload.transaction_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return WaitChallengeResponse(
        challenge_id=int(challenge.id),
        user_id=int(challenge.user_id),
        transaction_id=int(challenge.transaction_id or payload.transaction_id),
        status=challenge.status,
        expires_at=challenge.expires_at,
        discipline_bonus=int(challenge.discipline_bonus or 0),
        message="24-hour challenge started. If no similar purchase happens in 24h, you earn +5 discipline points.",
    )
