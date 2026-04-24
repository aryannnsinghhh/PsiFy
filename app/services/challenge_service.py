"""Friction challenge service for behavioral interventions and discipline bonuses."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy.orm import Session

from app.models import FinancialDisciplineScore, FrictionChallenge, Transaction


class FrictionChallengeService:
    """Handles wait-24-hours challenge lifecycle and discipline bonus rewards."""

    @staticmethod
    def _is_similar_purchase(tx: Transaction, challenge: FrictionChallenge) -> bool:
        amount_close = abs(float(tx.amount or 0.0) - float(challenge.amount or 0.0)) < 0.01
        category_match = (tx.category or "").strip().lower() == (challenge.category or "").strip().lower()
        merchant_match = (tx.merchant or "").strip().lower() == (challenge.merchant or "").strip().lower()
        return amount_close and category_match and merchant_match

    def _apply_discipline_bonus(self, db: Session, user_id: int, bonus_points: int) -> float:
        latest = (
            db.query(FinancialDisciplineScore)
            .filter(FinancialDisciplineScore.user_id == user_id)
            .order_by(FinancialDisciplineScore.calculated_at.desc(), FinancialDisciplineScore.id.desc())
            .first()
        )

        now = datetime.utcnow()
        if latest is None:
            new_score = float(min(100.0, max(0.0, 50.0 + float(bonus_points))))
            row = FinancialDisciplineScore(
                user_id=user_id,
                overall_score=new_score,
                spending_control_score=new_score,
                savings_consistency_score=new_score,
                budget_adherence_score=new_score,
                bias_resistance_score=new_score,
                period_start=now,
                period_end=now,
            )
        else:
            current_score = float(latest.overall_score or 50.0)
            new_score = float(min(100.0, max(0.0, current_score + float(bonus_points))))
            row = FinancialDisciplineScore(
                user_id=user_id,
                overall_score=new_score,
                spending_control_score=latest.spending_control_score,
                savings_consistency_score=latest.savings_consistency_score,
                budget_adherence_score=latest.budget_adherence_score,
                bias_resistance_score=(
                    min(100.0, (latest.bias_resistance_score or current_score) + float(bonus_points))
                    if latest.bias_resistance_score is not None
                    else new_score
                ),
                period_start=now,
                period_end=now,
            )

        db.add(row)
        return float(row.overall_score)

    def create_wait_24h_challenge(
        self,
        db: Session,
        user_id: int,
        transaction_id: int,
    ) -> FrictionChallenge:
        tx = (
            db.query(Transaction)
            .filter(Transaction.id == transaction_id, Transaction.user_id == user_id)
            .first()
        )
        if tx is None:
            raise ValueError("Transaction not found for this user")

        existing = (
            db.query(FrictionChallenge)
            .filter(
                FrictionChallenge.user_id == user_id,
                FrictionChallenge.transaction_id == transaction_id,
                FrictionChallenge.challenge_type == "wait_24h",
                FrictionChallenge.status == "pending",
            )
            .order_by(FrictionChallenge.started_at.desc(), FrictionChallenge.id.desc())
            .first()
        )
        if existing is not None:
            return existing

        started_at = datetime.utcnow()
        challenge = FrictionChallenge(
            user_id=user_id,
            transaction_id=transaction_id,
            challenge_type="wait_24h",
            status="pending",
            amount=float(tx.amount),
            category=(tx.category or "other").strip().lower(),
            merchant=(tx.merchant or "unknown").strip().lower(),
            discipline_bonus=0,
            details={"source": "instant_advice"},
            started_at=started_at,
            expires_at=started_at + timedelta(hours=24),
        )
        db.add(challenge)
        db.commit()
        db.refresh(challenge)
        return challenge

    def evaluate_pending_challenges(self, db: Session, user_id: Optional[int] = None) -> dict:
        now = datetime.utcnow()

        query = db.query(FrictionChallenge).filter(
            FrictionChallenge.status == "pending",
            FrictionChallenge.expires_at <= now,
        )
        if user_id is not None:
            query = query.filter(FrictionChallenge.user_id == user_id)

        due = query.order_by(FrictionChallenge.expires_at.asc(), FrictionChallenge.id.asc()).all()

        evaluated = 0
        bonus_awarded = 0
        for challenge in due:
            evaluated += 1

            purchases = (
                db.query(Transaction)
                .filter(
                    Transaction.user_id == challenge.user_id,
                    Transaction.id != challenge.transaction_id,
                    Transaction.transaction_date >= challenge.started_at,
                    Transaction.transaction_date <= challenge.expires_at,
                )
                .all()
            )

            bought_any_similar = any(self._is_similar_purchase(tx, challenge) for tx in purchases)
            if bought_any_similar:
                challenge.status = "completed_failed"
                challenge.discipline_bonus = 0
                challenge.details = {**(challenge.details or {}), "result": "similar_purchase_detected"}
            else:
                challenge.status = "completed_success"
                challenge.discipline_bonus = 5
                bonus_awarded += 5
                self._apply_discipline_bonus(db, challenge.user_id, 5)
                challenge.details = {**(challenge.details or {}), "result": "no_similar_purchase_24h"}

            challenge.resolved_at = now

        if evaluated:
            db.commit()

        return {
            "evaluated": int(evaluated),
            "bonus_awarded": int(bonus_awarded),
        }
