"""Hybrid inference service that combines specialist models and LSTM sequence modeling."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json

import joblib
import numpy as np
import pandas as pd
import torch
from loguru import logger
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import settings
from app.models import BiasDetection, NudgeLog, Prediction, ProcessedTransaction, Transaction, User
from app.schemas.predict import AnalyzeTransactionRequest, BehavioralReport
from ml_models.training.hybrid_lstm import HybridConfig, SpendingSpiralLSTM


class HybridInferenceEngine:
    """Runtime inference engine for PsyFi behavioral analysis."""

    RAW_FEATURE_COLS = [
        "amount",
        "year",
        "month",
        "day",
        "day_of_week",
        "hour",
        "is_weekend",
        "quarter",
        "is_recurring",
        "is_essential",
        "is_round_number",
        "is_impulse",
        "is_anomaly",
        "is_fraud",
        "time_since_last",
        "daily_transaction_count",
        "amount_zscore",
        "category_avg_amount",
        "user_avg_amount",
        "amount_deviation",
        "essential_ratio",
        "weekend_spending_ratio",
        "evening_spending_ratio",
        "merchant_frequency",
        "non_essential_spend_7d_avg",
        "non_essential_spend_14d_avg",
        "amount_x_impulse",
        "hour_x_category",
        "zscore_x_rolling",
    ]

    ANOMALY_FEATURE_COLS = [
        "amount",
        "hour",
        "day_of_week",
        "is_weekend",
        "time_since_last",
        "daily_transaction_count",
        "amount_zscore",
        "merchant_frequency",
    ]

    TREND_FEATURE_COLS = [
        "total_amount",
        "avg_amount",
        "transaction_count",
        "essential_ratio",
        "impulse_ratio",
    ]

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

    def __init__(self, models_dir: Optional[Path] = None):
        self.models_dir = Path(models_dir or settings.MODEL_PATH)

        self.training_metrics = self._load_json(self.models_dir / "training_metrics.json")
        self.spiral_metrics = self._load_json(self.models_dir / "spiral_lstm_metrics.json")

        self.persona_model = self._load_joblib("persona_classifier.joblib")
        self.persona_encoder = self._load_joblib("persona_encoder.joblib")
        self.overspending_model = self._load_joblib("overspending_predictor.joblib")
        self.anomaly_model = self._load_joblib("anomaly_detector.joblib")
        self.anomaly_scaler = self._load_joblib("anomaly_scaler.joblib")
        self.trend_model = self._load_joblib("trend_analyzer.joblib")
        self.trend_scaler = self._load_joblib("trend_scaler.joblib")
        self.bias_model = self._load_joblib("bias_detector.joblib")
        self.discipline_model = self._load_joblib("discipline_scorer.joblib")

        self.thresholds = {
            "overspending": float(self.training_metrics.get("overspending_predictor", {}).get("best_threshold", 0.60)),
            "bias": float(self.training_metrics.get("bias_detector", {}).get("best_threshold", 0.50)),
            "trend": float(self.training_metrics.get("trend_analyzer", {}).get("best_threshold", 0.60)),
            "spiral": float(self.spiral_metrics.get("val_best_threshold", 0.50)),
        }

        self.lstm_model, self.lstm_scaler, self.lstm_config, self.lstm_feature_cols = self._load_lstm_bundle()

        logger.info(
            "HybridInferenceEngine initialized: specialists + LSTM ready "
            f"(features={len(self.lstm_feature_cols)}, window={self.lstm_config.window_size})"
        )

    @staticmethod
    def _load_json(path: Path) -> Dict[str, Any]:
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _load_joblib(self, filename: str):
        path = self.models_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing model artifact: {path}")
        return joblib.load(path)

    def _load_lstm_bundle(self) -> Tuple[SpendingSpiralLSTM, Any, HybridConfig, List[str]]:
        model_path = self.models_dir / "spiral_lstm.pt"
        meta_path = self.models_dir / "spiral_lstm_meta.joblib"
        if not model_path.exists() or not meta_path.exists():
            raise FileNotFoundError("Hybrid LSTM artifacts not found in ml_models/saved_models")

        payload = joblib.load(meta_path)
        cfg = HybridConfig(**payload.get("config", {}))
        feature_cols = list(payload.get("feature_cols", []))
        scaler = payload.get("scaler")

        if scaler is None or not feature_cols:
            raise RuntimeError("Invalid LSTM metadata payload (missing scaler or feature_cols)")

        model = SpendingSpiralLSTM(
            input_dim=len(feature_cols),
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
            momentum_dim=cfg.momentum_dim,
        )
        state = torch.load(model_path, map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        return model, scaler, cfg, feature_cols

    @staticmethod
    def _safe_float(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except Exception:
            return default

    @staticmethod
    def _safe_bool(value: Any, default: bool = False) -> bool:
        if isinstance(value, bool):
            return value
        if value is None:
            return default
        if isinstance(value, (int, float)):
            return bool(value)
        text_value = str(value).strip().lower()
        if text_value in {"1", "true", "yes", "y"}:
            return True
        if text_value in {"0", "false", "no", "n"}:
            return False
        return default

    def _infer_income_level(self, monthly_income: float) -> str:
        if monthly_income <= 0:
            return "unknown"
        if monthly_income < 3000:
            return "low"
        if monthly_income < 9000:
            return "medium"
        return "high"

    def _infer_is_essential(self, category: str) -> bool:
        return (category or "").strip().lower() in self.ESSENTIAL_CATEGORIES

    def _ensure_user(self, db: Session, payload: AnalyzeTransactionRequest) -> User:
        user = db.query(User).filter(User.id == payload.user_id).first()
        if user is not None:
            return user

        username = f"user_{payload.user_id}"
        email = f"user_{payload.user_id}@psyfi.local"
        user = User(
            id=payload.user_id,
            username=username,
            email=email,
            full_name=f"User {payload.user_id}",
            monthly_income=0.0,
            monthly_budget=0.0,
            risk_tolerance=payload.risk_tolerance or "medium",
            financial_goals="[]",
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        return user

    def _fetch_recent_transactions(
        self,
        db: Session,
        user_id: int,
        lookback_days: int = 30,
        max_rows: int = 2000,
    ) -> List[Dict[str, Any]]:
        cutoff = datetime.utcnow() - timedelta(days=max(1, int(lookback_days)))
        query = text(
            """
            SELECT
                user_id,
                amount,
                category,
                merchant,
                payment_method,
                location,
                transaction_date,
                is_recurring,
                is_essential,
                is_anomaly
            FROM transactions
            WHERE user_id = :user_id
              AND transaction_date >= :cutoff
            ORDER BY transaction_date ASC, id ASC
            LIMIT :max_rows
            """
        )
        rows = db.execute(
            query,
            {
                "user_id": user_id,
                "cutoff": cutoff,
                "max_rows": int(max_rows),
            },
        ).mappings().all()
        return [dict(r) for r in rows]

    def _drop_matching_latest(
        self,
        history_rows: List[Dict[str, Any]],
        payload: AnalyzeTransactionRequest,
    ) -> List[Dict[str, Any]]:
        """Drop latest history row when it matches incoming payload to avoid double-counting."""
        if not history_rows:
            return history_rows

        latest = history_rows[-1]

        latest_category = str(latest.get("category") or "other").strip().lower()
        latest_merchant = str(latest.get("merchant") or "unknown").strip().lower()
        latest_payment = str(latest.get("payment_method") or "credit_card").strip().lower()
        latest_location = str(latest.get("location") or "unknown").strip().lower()
        latest_recurring = self._safe_bool(latest.get("is_recurring"), False)
        latest_essential = self._safe_bool(
            latest.get("is_essential"), self._infer_is_essential(latest_category)
        )

        incoming_category = str(payload.category or "other").strip().lower()
        incoming_merchant = str(payload.merchant or "unknown").strip().lower()
        incoming_payment = str(payload.payment_method or "credit_card").strip().lower()
        incoming_location = str(payload.location or "unknown").strip().lower()
        incoming_recurring = bool(payload.is_recurring)
        incoming_essential = payload.is_essential
        if incoming_essential is None:
            incoming_essential = self._infer_is_essential(incoming_category)

        amount_matches = abs(self._safe_float(latest.get("amount"), 0.0) - float(payload.amount)) < 0.01
        signature_matches = (
            latest_category == incoming_category
            and latest_merchant == incoming_merchant
            and latest_payment == incoming_payment
            and latest_location == incoming_location
            and latest_recurring == incoming_recurring
            and bool(latest_essential) == bool(incoming_essential)
        )

        if amount_matches and signature_matches:
            return history_rows[:-1]
        return history_rows

    def _count_similar_purchases_24h(
        self,
        history_rows: List[Dict[str, Any]],
        payload: AnalyzeTransactionRequest,
    ) -> int:
        """Count recent similar transactions in last 24 hours (merchant or category match)."""
        if not history_rows:
            return 0

        now_ts = pd.to_datetime(payload.transaction_date or datetime.utcnow(), errors="coerce")
        if pd.isna(now_ts):
            now_ts = pd.Timestamp(datetime.utcnow())

        lower_bound = now_ts - pd.Timedelta(hours=24)
        payload_category = (payload.category or "").strip().lower()
        payload_merchant = (payload.merchant or "unknown").strip().lower()

        count = 0
        for row in history_rows:
            row_ts = pd.to_datetime(row.get("transaction_date"), errors="coerce")
            if pd.isna(row_ts):
                continue
            if row_ts < lower_bound or row_ts > now_ts:
                continue

            row_category = (row.get("category") or "").strip().lower()
            row_merchant = (row.get("merchant") or "unknown").strip().lower()
            if row_category == payload_category or row_merchant == payload_merchant:
                count += 1

        return int(count)

    def _build_base_frame(
        self,
        payload: AnalyzeTransactionRequest,
        user: User,
        history_rows: List[Dict[str, Any]],
    ) -> pd.DataFrame:
        age_group = payload.age_group or "unknown"
        income_level = payload.income_level or self._infer_income_level(self._safe_float(user.monthly_income, 0.0))
        risk_tolerance = payload.risk_tolerance or user.risk_tolerance or "medium"

        records: List[Dict[str, Any]] = []
        for row in history_rows:
            ts = pd.to_datetime(row.get("transaction_date"), errors="coerce")
            if pd.isna(ts):
                continue

            category = (row.get("category") or "other").strip().lower()
            amount = self._safe_float(row.get("amount"), 0.0)
            is_essential = self._safe_bool(row.get("is_essential"), self._infer_is_essential(category))
            is_impulse = (not is_essential) and (amount >= 100.0 or ts.hour >= 20)

            records.append(
                {
                    "user_id": payload.user_id,
                    "date": ts.to_pydatetime(),
                    "amount": amount,
                    "category": category,
                    "merchant": row.get("merchant") or "unknown",
                    "payment_method": row.get("payment_method") or "credit_card",
                    "location": row.get("location") or "unknown",
                    "is_recurring": int(self._safe_bool(row.get("is_recurring"), False)),
                    "is_essential": int(is_essential),
                    "is_impulse": int(is_impulse),
                    "is_anomaly": int(self._safe_bool(row.get("is_anomaly"), False)),
                    "is_fraud": 0,
                    "user_persona": "unknown",
                    "age_group": age_group,
                    "income_level": income_level,
                    "risk_tolerance": risk_tolerance,
                    "data_source": "live_api",
                }
            )

        tx_time = payload.transaction_date or datetime.utcnow()
        incoming_category = payload.category.strip().lower()
        incoming_is_essential = payload.is_essential
        if incoming_is_essential is None:
            incoming_is_essential = self._infer_is_essential(incoming_category)

        incoming_is_impulse = (not incoming_is_essential) and (
            payload.amount >= 100.0 or tx_time.hour >= 20
        )

        records.append(
            {
                "user_id": payload.user_id,
                "date": tx_time,
                "amount": float(payload.amount),
                "category": incoming_category,
                "merchant": payload.merchant or "unknown",
                "payment_method": payload.payment_method or "credit_card",
                "location": payload.location or "unknown",
                "is_recurring": int(payload.is_recurring),
                "is_essential": int(incoming_is_essential),
                "is_impulse": int(incoming_is_impulse),
                "is_anomaly": 0,
                "is_fraud": 0,
                "user_persona": "unknown",
                "age_group": age_group,
                "income_level": income_level,
                "risk_tolerance": risk_tolerance,
                "data_source": "live_api",
            }
        )

        df = pd.DataFrame(records)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        # Keep the incoming transaction as the final row so analysis output
        # always corresponds to the transaction being evaluated right now.
        df = df.dropna(subset=["date"]).reset_index(drop=True)
        return df

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()

        work["year"] = work["date"].dt.year
        work["month"] = work["date"].dt.month
        work["day"] = work["date"].dt.day
        work["day_of_week"] = work["date"].dt.dayofweek
        work["hour"] = work["date"].dt.hour
        work["is_weekend"] = (work["day_of_week"] >= 5).astype(int)
        work["quarter"] = ((work["month"] - 1) // 3 + 1).astype(int)

        work["is_round_number"] = ((work["amount"] % 10).abs() < 1e-9).astype(int)

        work["time_since_last"] = work["date"].diff().dt.total_seconds().div(3600.0).fillna(24.0)
        work["daily_transaction_count"] = work.groupby(work["date"].dt.date).cumcount() + 1

        amount_std = float(work["amount"].std(ddof=0))
        if amount_std > 0:
            work["amount_zscore"] = (work["amount"] - work["amount"].mean()) / amount_std
        else:
            work["amount_zscore"] = 0.0

        work["category_avg_amount"] = work.groupby("category")["amount"].transform("mean")
        work["user_avg_amount"] = work["amount"].expanding().mean()
        work["amount_deviation"] = work["amount"] - work["user_avg_amount"]

        work["essential_ratio"] = work["is_essential"].expanding().mean().fillna(0.0)
        work["weekend_spending_ratio"] = work["is_weekend"].expanding().mean().fillna(0.0)
        evening_flag = (work["hour"] >= 18).astype(int)
        work["evening_spending_ratio"] = evening_flag.expanding().mean().fillna(0.0)

        work["merchant_frequency"] = work.groupby("merchant").cumcount() + 1

        roll = work[["date", "amount", "is_essential"]].copy().set_index("date")
        roll["non_essential_spend"] = roll["amount"] * (1.0 - roll["is_essential"])
        roll["non_essential_spend_7d_avg"] = roll["non_essential_spend"].rolling("7D", min_periods=1).mean()
        roll["non_essential_spend_14d_avg"] = roll["non_essential_spend"].rolling("14D", min_periods=1).mean()

        work["non_essential_spend_7d_avg"] = roll["non_essential_spend_7d_avg"].to_numpy(dtype=np.float32)
        work["non_essential_spend_14d_avg"] = roll["non_essential_spend_14d_avg"].to_numpy(dtype=np.float32)

        work["amount_x_impulse"] = work["amount"] * work["is_impulse"].fillna(0)
        category_code = pd.factorize(work["category"].fillna("unknown"))[0].astype(float) + 1.0
        work["hour_x_category"] = work["hour"].astype(float) * category_code

        rolling_baseline = work["non_essential_spend_7d_avg"].abs() + 1.0
        work["zscore_x_rolling"] = work["amount_zscore"] * (work["amount"] / rolling_baseline)
        work["zscore_x_rolling"] = work["zscore_x_rolling"].replace([np.inf, -np.inf], 0.0).fillna(0.0)

        for col in self.RAW_FEATURE_COLS:
            if col not in work.columns:
                work[col] = 0.0

        return work.fillna(0.0)

    def _predict_trend_probabilities(self, features_df: pd.DataFrame) -> np.ndarray:
        trend_frame = pd.DataFrame(
            {
                "total_amount": features_df["amount"].rolling(window=10, min_periods=1).sum(),
                "avg_amount": features_df["amount"].rolling(window=10, min_periods=1).mean(),
                "transaction_count": np.arange(1, len(features_df) + 1, dtype=np.float32),
                "essential_ratio": features_df["is_essential"].expanding().mean().fillna(0.0),
                "impulse_ratio": features_df["is_impulse"].expanding().mean().fillna(0.0),
            }
        )

        if self.trend_scaler is not None:
            x = self.trend_scaler.transform(trend_frame[self.TREND_FEATURE_COLS])
        else:
            x = trend_frame[self.TREND_FEATURE_COLS].to_numpy(dtype=np.float32)

        probs = self.trend_model.predict_proba(x)
        probs = np.asarray(probs, dtype=np.float32)
        if probs.ndim == 1:
            return probs
        if probs.shape[1] == 1:
            return probs[:, 0]
        return probs[:, 1]

    def _run_specialists(self, features_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        x = features_df.copy()
        stacked = pd.DataFrame(index=x.index)

        persona_probs = np.asarray(self.persona_model.predict_proba(x), dtype=np.float32)
        for i in range(persona_probs.shape[1]):
            stacked[f"persona_prob_{i}"] = persona_probs[:, i]

        persona_pred = np.asarray(self.persona_model.predict(x))
        if self.persona_encoder is not None:
            persona_labels = self.persona_encoder.inverse_transform(persona_pred.astype(int))
        else:
            persona_labels = persona_pred.astype(str)

        over_probs = np.asarray(self.overspending_model.predict_proba(x), dtype=np.float32)
        if over_probs.shape[1] == 1:
            stacked["overspending_prob"] = over_probs[:, 0]
        else:
            stacked["overspending_prob"] = over_probs[:, 1]

        stacked["trend_up_prob"] = self._predict_trend_probabilities(x)

        bias_probs = np.asarray(self.bias_model.predict_proba(x), dtype=np.float32)
        if bias_probs.shape[1] == 1:
            stacked["bias_prob_0"] = 1.0 - bias_probs[:, 0]
            stacked["bias_prob_1"] = bias_probs[:, 0]
        else:
            for i in range(bias_probs.shape[1]):
                stacked[f"bias_prob_{i}"] = bias_probs[:, i]

        if hasattr(self.discipline_model, "predict_proba"):
            disc_probs = np.asarray(self.discipline_model.predict_proba(x), dtype=np.float32)
            if disc_probs.shape[1] == 1:
                stacked["discipline_score_norm"] = disc_probs[:, 0]
            else:
                stacked["discipline_score_norm"] = disc_probs[:, 1]
        else:
            disc_pred = np.asarray(self.discipline_model.predict(x), dtype=np.float32)
            if disc_pred.ndim > 1:
                disc_pred = disc_pred[:, 0]
            stacked["discipline_score_norm"] = np.clip(disc_pred / 100.0, 0.0, 1.0)

        anomaly_x = x[self.ANOMALY_FEATURE_COLS].fillna(0.0)
        anomaly_scaled = self.anomaly_scaler.transform(anomaly_x)
        anomaly_decision = self.anomaly_model.decision_function(anomaly_scaled)
        stacked["anomaly_confidence"] = np.clip((anomaly_decision + 1.0) / 2.0, 0.0, 1.0)

        stacked = stacked.fillna(0.0)
        latest_idx = stacked.index[-1]

        latest_signals = {
            "persona": str(persona_labels[-1]),
            "overspending_probability": float(stacked.loc[latest_idx, "overspending_prob"]),
            "trend_up_probability": float(stacked.loc[latest_idx, "trend_up_prob"]),
            "bias_probability": float(stacked.loc[latest_idx, "bias_prob_1"] if "bias_prob_1" in stacked.columns else 0.0),
            "discipline_score_norm": float(stacked.loc[latest_idx, "discipline_score_norm"]),
            "anomaly_confidence": float(stacked.loc[latest_idx, "anomaly_confidence"]),
        }

        return stacked, latest_signals

    def _run_lstm(self, features_df: pd.DataFrame, specialist_df: pd.DataFrame) -> Tuple[float, List[float]]:
        hybrid = pd.concat([features_df[self.RAW_FEATURE_COLS], specialist_df], axis=1)
        feature_matrix = hybrid.reindex(columns=self.lstm_feature_cols, fill_value=0.0)
        scaled = self.lstm_scaler.transform(feature_matrix.fillna(0.0))

        seq = scaled[-self.lstm_config.window_size :]
        if len(seq) < self.lstm_config.window_size:
            pad_len = self.lstm_config.window_size - len(seq)
            seq = np.vstack([np.zeros((pad_len, seq.shape[1]), dtype=np.float32), seq])

        x = torch.tensor(seq[None, :, :], dtype=torch.float32)
        with torch.no_grad():
            out = self.lstm_model(x)
            risk = float(out["refined_risk_score"].cpu().numpy()[0])
            momentum_vector = out["momentum_vector"].cpu().numpy()[0].astype(float).tolist()

        return float(np.clip(risk, 0.0, 1.0)), momentum_vector

    @staticmethod
    def _derive_primary_bias(latest_row: pd.Series, bias_probability: float) -> str:
        amount = float(latest_row.get("amount", 0.0))
        hour = int(latest_row.get("hour", 12))
        is_essential = bool(int(latest_row.get("is_essential", 0)))
        is_impulse = bool(int(latest_row.get("is_impulse", 0)))
        is_round = bool(int(latest_row.get("is_round_number", 0)))

        category_avg = max(float(latest_row.get("category_avg_amount", amount or 1.0)), 1.0)
        user_avg = max(float(latest_row.get("user_avg_amount", amount or 1.0)), 1.0)

        category_ratio = amount / category_avg
        user_ratio = amount / user_avg
        amount_deviation = amount - user_avg

        # Keep daytime round-number purchases as mental accounting.
        if is_round and (not is_essential) and amount >= 50.0 and hour < 20:
            return "mental_accounting"

        # Late-night non-essential impulse should map to present bias.
        if is_impulse and (not is_essential) and hour >= 20:
            return "present_bias"

        if category_ratio >= 1.45 and amount_deviation >= 20.0:
            return "anchoring_bias"
        if user_ratio >= 1.35 and amount_deviation >= 35.0:
            return "loss_aversion"
        if bias_probability >= 0.60:
            return "confirmation_bias"
        return "balanced"

    @staticmethod
    def _severity_from_risk(risk_score: float) -> str:
        if risk_score >= 0.80:
            return "high"
        if risk_score >= 0.60:
            return "medium"
        return "low"

    @staticmethod
    def _json_safe(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: HybridInferenceEngine._json_safe(v) for k, v in value.items()}
        if isinstance(value, list):
            return [HybridInferenceEngine._json_safe(v) for v in value]
        if isinstance(value, tuple):
            return [HybridInferenceEngine._json_safe(v) for v in value]
        if isinstance(value, datetime):
            return value.isoformat()
        if isinstance(value, pd.Timestamp):
            return value.to_pydatetime().isoformat()
        if isinstance(value, np.datetime64):
            return pd.to_datetime(value).to_pydatetime().isoformat()
        if isinstance(value, (np.float32, np.float64, np.float16)):
            return float(value)
        if isinstance(value, (np.int32, np.int64, np.int16, np.int8)):
            return int(value)
        if isinstance(value, (np.bool_,)):
            return bool(value)
        return value

    def _persist_outputs(
        self,
        db: Session,
        payload: AnalyzeTransactionRequest,
        report: BehavioralReport,
        raw_ml_data: Dict[str, Any],
        processed_payload: Dict[str, Any],
        source_transaction_id: Optional[int] = None,
    ) -> Dict[str, int]:
        tx_time = payload.transaction_date or datetime.utcnow()
        anomaly_flag = raw_ml_data["specialist"]["anomaly_confidence"] < 0.40

        if source_transaction_id is not None:
            tx = (
                db.query(Transaction)
                .filter(
                    Transaction.id == source_transaction_id,
                    Transaction.user_id == payload.user_id,
                )
                .first()
            )
            if tx is None:
                raise RuntimeError("Source transaction not found for analysis persistence")
            tx_time = tx.transaction_date or tx_time
        else:
            is_essential = payload.is_essential
            if is_essential is None:
                is_essential = self._infer_is_essential(payload.category)

            tx = Transaction(
                user_id=payload.user_id,
                amount=float(payload.amount),
                category=payload.category,
                subcategory=None,
                merchant=payload.merchant or "unknown",
                description=payload.description,
                payment_method=payload.payment_method or "credit_card",
                location=payload.location or "unknown",
                transaction_date=tx_time,
                is_recurring=bool(payload.is_recurring),
                is_essential=bool(is_essential),
                is_anomaly=bool(anomaly_flag),
            )
            db.add(tx)
            db.flush()

        processed_row = ProcessedTransaction(
            user_id=payload.user_id,
            source_transaction_id=tx.id,
            processed_features=self._json_safe(processed_payload),
        )
        db.add(processed_row)

        prediction = Prediction(
            user_id=payload.user_id,
            prediction_type="behavioral_analysis",
            prediction_value="spiral" if report.is_spiral else "stable",
            confidence_score=float(report.risk_score),
            model_name="hybrid_lstm_ensemble",
            model_version="v1",
            details=self._json_safe(raw_ml_data),
        )
        db.add(prediction)

        bias = BiasDetection(
            user_id=payload.user_id,
            bias_type=report.primary_bias,
            severity=self._severity_from_risk(report.risk_score),
            confidence=float(raw_ml_data["specialist"].get("bias_probability", 0.0)),
            context=f"{payload.category} spend at {tx_time.isoformat()}",
            evidence=self._json_safe(
                {
                    "source_transaction_id": int(tx.id),
                    "momentum_vector": report.momentum_vector,
                    "persona": report.persona,
                    "risk_score": report.risk_score,
                }
            ),
            nudge_generated=None,
        )
        db.add(bias)
        db.flush()
        db.commit()

        return {
            "transaction_id": int(tx.id),
            "prediction_id": int(prediction.id),
            "bias_detection_id": int(bias.id),
            "processed_row_id": int(processed_row.id),
        }

    def store_nudge(
        self,
        db: Session,
        user_id: int,
        nudge_text: str,
        tone: str,
        risk_score: float,
        source: str = "quick",
        link_latest_bias: bool = True,
    ) -> int:
        """Persist nudge text for report generation and update latest bias row."""
        if link_latest_bias:
            latest_bias = (
                db.query(BiasDetection)
                .filter(BiasDetection.user_id == user_id)
                .order_by(BiasDetection.detected_at.desc(), BiasDetection.id.desc())
                .first()
            )
            if latest_bias is not None:
                latest_bias.nudge_generated = nudge_text

        nudge = NudgeLog(
            user_id=user_id,
            tone=tone,
            nudge_text=nudge_text,
            risk_score=float(risk_score),
            source=source,
        )
        db.add(nudge)
        db.commit()
        db.refresh(nudge)
        return int(nudge.id)

    def analyze(
        self,
        payload: AnalyzeTransactionRequest,
        db: Session,
        persist: bool = True,
        dedupe_latest_match: bool = False,
        lookback_days: int = 7,
        history_limit: int = 2000,
        source_transaction_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run full pipeline and return report + raw ML payload."""
        user = self._ensure_user(db, payload)
        window_history_rows = self._fetch_recent_transactions(
            db,
            payload.user_id,
            lookback_days=lookback_days,
        )
        history_rows = window_history_rows
        if dedupe_latest_match:
            history_rows = self._drop_matching_latest(history_rows, payload)

        history_limit = max(1, int(history_limit))
        if len(history_rows) > history_limit:
            history_rows = history_rows[-history_limit:]

        similar_recent_count = self._count_similar_purchases_24h(history_rows, payload)

        base_frame = self._build_base_frame(payload, user, history_rows)
        if base_frame.empty:
            raise RuntimeError("Unable to build feature frame for inference")

        features_df = self._engineer_features(base_frame)
        specialist_df, latest_signals = self._run_specialists(features_df)

        if len(specialist_df) >= 2:
            prev_idx = specialist_df.index[-2]
            latest_idx = specialist_df.index[-1]
            discipline_prev = float(specialist_df.loc[prev_idx, "discipline_score_norm"])
            discipline_curr = float(specialist_df.loc[latest_idx, "discipline_score_norm"])
        else:
            discipline_prev = float(latest_signals.get("discipline_score_norm", 0.0))
            discipline_curr = float(latest_signals.get("discipline_score_norm", 0.0))

        discipline_delta = float(discipline_curr - discipline_prev)
        latest_signals["discipline_delta"] = discipline_delta
        latest_signals["discipline_improving"] = bool(discipline_delta > 0.005)

        lstm_risk, momentum_vector = self._run_lstm(features_df, specialist_df)
        momentum_scalar = float(np.mean(momentum_vector))
        latest_row = features_df.iloc[-1]

        specialist_risk = float(
            np.clip(
                0.45 * latest_signals["overspending_probability"]
                + 0.20 * latest_signals["bias_probability"]
                + 0.15 * (1.0 - latest_signals["discipline_score_norm"])
                + 0.10 * latest_signals["trend_up_probability"]
                + 0.10 * (1.0 - latest_signals["anomaly_confidence"]),
                0.0,
                1.0,
            )
        )

        tx_amount = float(latest_row.get("amount", 0.0))
        tx_hour = int(latest_row.get("hour", 12))
        tx_is_essential = bool(int(latest_row.get("is_essential", 0)))
        tx_is_impulse = bool(int(latest_row.get("is_impulse", 0)))
        tx_category_avg = max(float(latest_row.get("category_avg_amount", tx_amount or 1.0)), 1.0)
        tx_user_avg = max(float(latest_row.get("user_avg_amount", tx_amount or 1.0)), 1.0)

        rule_risk_delta = 0.0
        if tx_is_impulse and not tx_is_essential:
            rule_risk_delta += 0.10
        if (not tx_is_essential) and tx_hour >= 22:
            rule_risk_delta += 0.10
        if (not tx_is_essential) and tx_amount >= max(300.0, tx_user_avg * 1.30):
            rule_risk_delta += 0.10
        if (not tx_is_essential) and tx_amount >= 500.0:
            rule_risk_delta += 0.12
        if (not tx_is_essential) and tx_amount >= 1000.0:
            rule_risk_delta += 0.08
        if tx_amount >= tx_category_avg * 1.50:
            rule_risk_delta += 0.06
        if tx_is_essential and tx_hour < 20 and tx_amount <= tx_category_avg * 1.20:
            rule_risk_delta -= 0.10
        if tx_is_essential and tx_amount <= tx_user_avg * 1.10:
            rule_risk_delta -= 0.08
        if tx_is_essential and tx_amount <= 120.0:
            rule_risk_delta -= 0.10

        calibrated_specialist_risk = float(np.clip(specialist_risk + rule_risk_delta, 0.0, 1.0))

        blended_risk = float(np.clip(0.58 * lstm_risk + 0.42 * calibrated_specialist_risk, 0.0, 1.0))
        final_risk = float(np.clip(max(blended_risk, calibrated_specialist_risk * 0.80), 0.0, 1.0))
        latest_signals["rule_risk_delta"] = float(rule_risk_delta)
        latest_signals["calibrated_specialist_risk"] = float(calibrated_specialist_risk)

        dynamic_threshold = self.thresholds["spiral"]
        if momentum_scalar > 0.12:
            dynamic_threshold -= 0.03
        elif momentum_scalar < -0.12:
            dynamic_threshold += 0.03
        dynamic_threshold = float(np.clip(dynamic_threshold, 0.35, 0.85))

        primary_bias = self._derive_primary_bias(latest_row, latest_signals["bias_probability"])

        report = BehavioralReport(
            risk_score=final_risk,
            momentum=float(np.clip(momentum_scalar, -1.0, 1.0)),
            momentum_vector=[float(x) for x in momentum_vector],
            primary_bias=primary_bias,
            persona=latest_signals["persona"],
            is_spiral=bool(final_risk >= dynamic_threshold),
        )

        raw_ml_data: Dict[str, Any] = {
            "thresholds": self.thresholds,
            "dynamic_spiral_threshold": dynamic_threshold,
            "lstm": {
                "risk_score": lstm_risk,
                "momentum_vector": [float(x) for x in momentum_vector],
                "window_size": int(self.lstm_config.window_size),
            },
            "specialist": {
                **latest_signals,
                "specialist_risk_blend": specialist_risk,
            },
            "history": {
                "sequence_rows_used": int(len(features_df)),
                "recent_db_transactions": int(len(history_rows)),
                "past_transactions_used": int(len(history_rows)),
                "window_transactions_found": int(len(window_history_rows)),
                "history_limit": int(history_limit),
                "lookback_days": int(max(1, int(lookback_days))),
                "similar_purchases_24h": int(similar_recent_count),
            },
        }

        if persist:
            latest_processed = features_df.iloc[-1].to_dict()
            persistence_meta = self._persist_outputs(
                db,
                payload,
                report,
                raw_ml_data,
                latest_processed,
                source_transaction_id=source_transaction_id,
            )
        else:
            persistence_meta = {
                "transaction_id": None,
                "prediction_id": None,
                "bias_detection_id": None,
                "processed_row_id": None,
            }

        raw_ml_data["persistence"] = persistence_meta

        return {
            "behavioral_report": report,
            "raw_ml_data": self._json_safe(raw_ml_data),
        }
