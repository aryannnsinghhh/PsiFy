"""Portal API: login, transaction history and personalized report."""

from __future__ import annotations

from datetime import datetime, timedelta
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import (
    BiasDetection,
    FinancialDisciplineScore,
    FrictionChallenge,
    NudgeLog,
    Prediction,
    ProcessedTransaction,
    SpendingPersona,
    Transaction,
    User,
)
from app.schemas import (
    ClearHistoryResponse,
    DeleteHistoryItemResponse,
    SignupRequest,
    LoginRequest,
    LoginResponse,
    PersonalizedReportResponse,
    PersonalizedSummary,
    TransactionHistoryItem,
    TransactionHistoryResponse,
)
from app.services import FrictionChallengeService, GeminiCoach, PersonalizedReportService

router = APIRouter(prefix="/api/v1/portal", tags=["Portal"])


@lru_cache(maxsize=1)
def get_report_service() -> PersonalizedReportService:
    return PersonalizedReportService()


@lru_cache(maxsize=1)
def get_gemini_coach() -> GeminiCoach:
    return GeminiCoach()


@lru_cache(maxsize=1)
def get_challenge_service() -> FrictionChallengeService:
    return FrictionChallengeService()


def _scope_start(scope: Literal["all", "week", "today"]) -> datetime | None:
    now = datetime.utcnow()
    start_of_today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if scope == "today":
        return start_of_today
    if scope == "week":
        return start_of_today - timedelta(days=6)
    return None


def _safe_email(username: str, email: str | None) -> str:
    if email and "@" in email:
        return email.strip().lower()
    return f"{username.strip().lower()}@psyfi.local"


@router.post("/signup", response_model=LoginResponse)
def signup(payload: SignupRequest, db: Session = Depends(get_db)) -> LoginResponse:
    username = payload.username.strip()
    if not username:
        raise HTTPException(status_code=400, detail="Username is required")

    email = _safe_email(username, payload.email)

    existing = (
        db.query(User)
        .filter(or_(User.username == username, User.email == email))
        .first()
    )
    if existing is not None:
        raise HTTPException(status_code=409, detail="Account already exists. Please login.")

    user = User(
        username=username,
        email=email,
        full_name=payload.full_name,
        monthly_income=float(payload.monthly_income or 0.0),
        monthly_budget=float(payload.monthly_budget or 0.0),
        risk_tolerance=payload.risk_tolerance or "medium",
        financial_goals="[]",
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    return LoginResponse(
        user_id=int(user.id),
        username=user.username,
        email=user.email,
        full_name=user.full_name,
        monthly_income=float(user.monthly_income or 0.0),
        monthly_budget=float(user.monthly_budget or 0.0),
        risk_tolerance=user.risk_tolerance or "medium",
        message="Account created. Please login.",
    )


@router.post("/login", response_model=LoginResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> LoginResponse:
    username = payload.username.strip()
    if not username:
        raise HTTPException(status_code=400, detail="Username is required")

    user = db.query(User).filter(User.username == username).first()
    if user is None and payload.email:
        email = _safe_email(username, payload.email)
        user = db.query(User).filter(User.email == email).first()

    if user is None:
        raise HTTPException(status_code=404, detail="User not found. Please sign up first.")

    get_challenge_service().evaluate_pending_challenges(db, user_id=int(user.id))

    return LoginResponse(
        user_id=int(user.id),
        username=user.username,
        email=user.email,
        full_name=user.full_name,
        monthly_income=float(user.monthly_income or 0.0),
        monthly_budget=float(user.monthly_budget or 0.0),
        risk_tolerance=user.risk_tolerance or "medium",
        message="Welcome back",
    )


@router.get("/{user_id}/history", response_model=TransactionHistoryResponse)
def history(
    user_id: int,
    scope: Literal["all", "week", "today"] = Query(default="all"),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> TransactionHistoryResponse:
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")

    get_challenge_service().evaluate_pending_challenges(db, user_id=user_id)

    tx_query = db.query(Transaction).filter(Transaction.user_id == user_id)
    scope_start = _scope_start(scope)
    if scope_start is not None:
        tx_query = tx_query.filter(Transaction.transaction_date >= scope_start)

    tx_rows = tx_query.order_by(Transaction.transaction_date.desc(), Transaction.id.desc()).limit(limit).all()

    bias_rows = (
        db.query(BiasDetection)
        .filter(BiasDetection.user_id == user_id)
        .order_by(BiasDetection.detected_at.desc(), BiasDetection.id.desc())
        .limit(max(200, limit * 5))
        .all()
    )
    tx_id_set = {int(t.id) for t in tx_rows}
    bias_by_tx_id: dict[int, str] = {}
    for b in bias_rows:
        evidence = b.evidence or {}
        if not isinstance(evidence, dict):
            continue
        source_tx_id = evidence.get("source_transaction_id")
        if source_tx_id is None:
            continue
        try:
            tx_id = int(source_tx_id)
        except Exception:
            continue
        if tx_id not in tx_id_set:
            continue
        if tx_id not in bias_by_tx_id:
            bias_by_tx_id[tx_id] = str(b.bias_type or "").strip() or "balanced"

    items = [
        TransactionHistoryItem(
            id=int(t.id),
            amount=float(t.amount),
            category=t.category,
            merchant=t.merchant,
            payment_method=t.payment_method,
            location=t.location,
            transaction_date=t.transaction_date,
            is_recurring=bool(t.is_recurring),
            is_essential=bool(t.is_essential),
            is_anomaly=bool(t.is_anomaly),
            bias_detected=bias_by_tx_id.get(int(t.id)),
        )
        for t in tx_rows
    ]

    return TransactionHistoryResponse(
        user_id=user_id,
        total_returned=len(items),
        transactions=items,
    )


@router.delete("/{user_id}/history", response_model=ClearHistoryResponse)
def clear_history(user_id: int, db: Session = Depends(get_db)) -> ClearHistoryResponse:
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")

    try:
        deleted_counts = {
            "friction_challenges": db.query(FrictionChallenge).filter(FrictionChallenge.user_id == user_id).delete(synchronize_session=False),
            "processed_transactions": db.query(ProcessedTransaction).filter(ProcessedTransaction.user_id == user_id).delete(synchronize_session=False),
            "bias_detections": db.query(BiasDetection).filter(BiasDetection.user_id == user_id).delete(synchronize_session=False),
            "predictions": db.query(Prediction).filter(Prediction.user_id == user_id).delete(synchronize_session=False),
            "nudge_logs": db.query(NudgeLog).filter(NudgeLog.user_id == user_id).delete(synchronize_session=False),
            "financial_discipline_scores": db.query(FinancialDisciplineScore).filter(FinancialDisciplineScore.user_id == user_id).delete(synchronize_session=False),
            "spending_personas": db.query(SpendingPersona).filter(SpendingPersona.user_id == user_id).delete(synchronize_session=False),
            "transactions": db.query(Transaction).filter(Transaction.user_id == user_id).delete(synchronize_session=False),
        }
        db.commit()
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail="Failed to clear history") from exc

    deleted_transactions = int(deleted_counts.get("transactions", 0))
    deleted_related = int(
        sum(v for k, v in deleted_counts.items() if k != "transactions")
    )

    return ClearHistoryResponse(
        user_id=user_id,
        deleted_transactions=deleted_transactions,
        deleted_related_records=deleted_related,
        details={k: int(v) for k, v in deleted_counts.items()},
        message="History deleted successfully.",
    )


@router.delete("/{user_id}/history/{transaction_id}", response_model=DeleteHistoryItemResponse)
def delete_history_item(
    user_id: int,
    transaction_id: int,
    db: Session = Depends(get_db),
) -> DeleteHistoryItemResponse:
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")

    tx = (
        db.query(Transaction)
        .filter(Transaction.id == transaction_id, Transaction.user_id == user_id)
        .first()
    )
    if tx is None:
        raise HTTPException(status_code=404, detail="Transaction not found for this user")

    try:
        deleted_counts = {
            "friction_challenges": db.query(FrictionChallenge)
            .filter(
                FrictionChallenge.user_id == user_id,
                FrictionChallenge.transaction_id == transaction_id,
            )
            .delete(synchronize_session=False),
            "processed_transactions": db.query(ProcessedTransaction)
            .filter(
                ProcessedTransaction.user_id == user_id,
                ProcessedTransaction.source_transaction_id == transaction_id,
            )
            .delete(synchronize_session=False),
        }

        bias_ids_to_delete: list[int] = []
        for bias in db.query(BiasDetection).filter(BiasDetection.user_id == user_id).all():
            evidence = bias.evidence or {}
            if not isinstance(evidence, dict):
                continue
            source_tx_id = evidence.get("source_transaction_id")
            try:
                if int(source_tx_id) == transaction_id:
                    bias_ids_to_delete.append(int(bias.id))
            except Exception:
                continue

        if bias_ids_to_delete:
            deleted_counts["bias_detections"] = db.query(BiasDetection).filter(
                BiasDetection.id.in_(bias_ids_to_delete)
            ).delete(synchronize_session=False)
        else:
            deleted_counts["bias_detections"] = 0

        prediction_ids_to_delete: list[int] = []
        for pred in db.query(Prediction).filter(Prediction.user_id == user_id).all():
            details = pred.details or {}
            if not isinstance(details, dict):
                continue
            persistence = details.get("persistence") or {}
            if not isinstance(persistence, dict):
                continue
            source_tx_id = persistence.get("transaction_id")
            try:
                if int(source_tx_id) == transaction_id:
                    prediction_ids_to_delete.append(int(pred.id))
            except Exception:
                continue

        if prediction_ids_to_delete:
            deleted_counts["predictions"] = db.query(Prediction).filter(
                Prediction.id.in_(prediction_ids_to_delete)
            ).delete(synchronize_session=False)
        else:
            deleted_counts["predictions"] = 0

        deleted_counts["transactions"] = db.query(Transaction).filter(
            Transaction.id == transaction_id,
            Transaction.user_id == user_id,
        ).delete(synchronize_session=False)

        db.commit()
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail="Failed to delete history row") from exc

    deleted_related = int(sum(v for k, v in deleted_counts.items() if k != "transactions"))
    return DeleteHistoryItemResponse(
        user_id=user_id,
        transaction_id=transaction_id,
        deleted_related_records=deleted_related,
        details={k: int(v) for k, v in deleted_counts.items()},
        message="Transaction deleted successfully.",
    )


@router.post("/{user_id}/report", response_model=PersonalizedReportResponse)
def personalized_report(
    user_id: int,
    scope: Literal["all", "week", "today"] = Query(default="all"),
    db: Session = Depends(get_db),
) -> PersonalizedReportResponse:
    report_service = get_report_service()
    coach = get_gemini_coach()

    if not report_service.user_exists(db, user_id):
        raise HTTPException(status_code=404, detail="User not found")

    get_challenge_service().evaluate_pending_challenges(db, user_id=user_id)

    summary = report_service.build_summary(db, user_id, scope=scope)

    general = coach.generate_general_nudge(summary)

    return PersonalizedReportResponse(
        user_id=user_id,
        summary=PersonalizedSummary(**summary),
        general_nudge=general["nudge"],
        used_fallback=bool(general.get("used_fallback", True)),
    )
