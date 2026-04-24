"""Personalized reporting service for portal flow."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Literal

import numpy as np
from sqlalchemy.orm import Session

from app.models import BiasDetection, Prediction, Transaction, User


class PersonalizedReportService:
    """Builds summary metrics from stored transactions and predictions."""

    @staticmethod
    def _scope_start(scope: Literal["all", "week", "today"]) -> datetime | None:
        now = datetime.utcnow()
        start_of_today = now.replace(hour=0, minute=0, second=0, microsecond=0)
        if scope == "today":
            return start_of_today
        if scope == "week":
            return start_of_today - timedelta(days=6)
        return None

    @staticmethod
    def _risk_trend(values: List[float]) -> str:
        if len(values) < 4:
            return "stable"
        half = len(values) // 2
        early = float(np.mean(values[:half]))
        late = float(np.mean(values[half:]))
        if late < early - 0.05:
            return "improving"
        if late > early + 0.05:
            return "worsening"
        return "stable"

    def build_summary(
        self,
        db: Session,
        user_id: int,
        scope: Literal["all", "week", "today"] = "all",
    ) -> Dict[str, Any]:
        scope_start = self._scope_start(scope)

        tx_query = db.query(Transaction).filter(Transaction.user_id == user_id)
        if scope_start is not None:
            tx_query = tx_query.filter(Transaction.transaction_date >= scope_start)
        tx_rows = tx_query.order_by(Transaction.transaction_date.desc(), Transaction.id.desc()).limit(400).all()

        prediction_query = db.query(Prediction).filter(
            Prediction.user_id == user_id,
            Prediction.prediction_type == "behavioral_analysis",
        )
        if scope_start is not None:
            prediction_query = prediction_query.filter(Prediction.predicted_at >= scope_start)
        prediction_rows = prediction_query.order_by(Prediction.predicted_at.desc(), Prediction.id.desc()).limit(30).all()

        bias_query = db.query(BiasDetection).filter(BiasDetection.user_id == user_id)
        if scope_start is not None:
            bias_query = bias_query.filter(BiasDetection.detected_at >= scope_start)
        bias_rows = bias_query.order_by(BiasDetection.detected_at.desc(), BiasDetection.id.desc()).limit(50).all()

        if not tx_rows:
            return {
                "total_transactions": 0,
                "total_spend": 0.0,
                "average_transaction": 0.0,
                "essential_ratio": 0.0,
                "impulse_ratio": 0.0,
                "recent_30d_spend": 0.0,
                "average_risk_last10": 0.0,
                "risk_trend": "stable",
                "dominant_bias": "balanced",
                "top_categories": [],
                "last_persona": "unknown",
            }

        amounts = [float(r.amount) for r in tx_rows]
        total_spend = float(np.sum(amounts))
        avg_amount = float(np.mean(amounts))

        essential_flags = [1.0 if bool(r.is_essential) else 0.0 for r in tx_rows]
        essential_ratio = float(np.mean(essential_flags)) if essential_flags else 0.0

        impulse_flags = []
        for r in tx_rows:
            category = (r.category or "").lower()
            hour = r.transaction_date.hour if r.transaction_date else 12
            impulse_flags.append(
                1.0
                if (
                    (not bool(r.is_essential))
                    and (float(r.amount) >= 100 or hour >= 20 or category in {"shopping", "entertainment", "travel"})
                )
                else 0.0
            )
        impulse_ratio = float(np.mean(impulse_flags)) if impulse_flags else 0.0

        if scope == "all":
            cutoff = datetime.utcnow() - timedelta(days=30)
            recent_30d_spend = float(
                np.sum([float(r.amount) for r in tx_rows if r.transaction_date and r.transaction_date >= cutoff])
            )
        else:
            recent_30d_spend = total_spend

        risk_values = [float(r.confidence_score or 0.0) for r in prediction_rows][:10]
        avg_risk_last10 = float(np.mean(risk_values)) if risk_values else 0.0
        risk_trend = self._risk_trend(list(reversed(risk_values))) if risk_values else "stable"

        bias_counts: Dict[str, int] = {}
        for b in bias_rows:
            key = (b.bias_type or "balanced").strip() or "balanced"
            bias_counts[key] = bias_counts.get(key, 0) + 1
        dominant_bias = max(bias_counts, key=bias_counts.get) if bias_counts else "balanced"

        category_counts: Dict[str, int] = {}
        for t in tx_rows:
            category = (t.category or "other").strip().lower()
            category_counts[category] = category_counts.get(category, 0) + 1
        top_categories = [k for k, _ in sorted(category_counts.items(), key=lambda kv: kv[1], reverse=True)[:3]]

        last_persona = "unknown"
        for pred in prediction_rows:
            details = pred.details or {}
            if isinstance(details, dict):
                specialist = details.get("specialist", {})
                persona = specialist.get("persona")
                if persona:
                    last_persona = str(persona)
                    break

        return {
            "total_transactions": int(len(tx_rows)),
            "total_spend": round(total_spend, 2),
            "average_transaction": round(avg_amount, 2),
            "essential_ratio": round(essential_ratio, 4),
            "impulse_ratio": round(impulse_ratio, 4),
            "recent_30d_spend": round(recent_30d_spend, 2),
            "average_risk_last10": round(avg_risk_last10, 4),
            "risk_trend": risk_trend,
            "dominant_bias": dominant_bias,
            "top_categories": top_categories,
            "last_persona": last_persona,
        }

    def user_exists(self, db: Session, user_id: int) -> bool:
        return db.query(User).filter(User.id == user_id).first() is not None
