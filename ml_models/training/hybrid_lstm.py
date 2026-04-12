"""Hybrid sequence modeling for PsyFi spending spiral detection.

This module builds stacked sequence features from:
1) Causal raw transaction features
2) Frozen specialist model probabilities/logits

Then trains a lightweight PyTorch LSTM (CPU-friendly) that outputs:
- refined_risk_score: float in [0, 1]
- momentum_vector: 3 directional values
- spiral_detected: bool threshold on refined risk
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, IsolationForest, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score, recall_score, f1_score, balanced_accuracy_score
from sklearn.preprocessing import OneHotEncoder


@dataclass
class HybridConfig:
    window_size: int = 10
    horizon_days: int = 7
    batch_size: int = 128
    hidden_size: int = 64
    num_layers: int = 1
    dropout: float = 0.10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 12
    risk_threshold: float = 0.65
    momentum_dim: int = 3


class SequenceDataset(Dataset):
    def __init__(self, x: np.ndarray, y_risk: np.ndarray, y_momentum: np.ndarray):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y_risk = torch.tensor(y_risk, dtype=torch.float32)
        self.y_momentum = torch.tensor(y_momentum, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y_risk[idx], self.y_momentum[idx]


class SpendingSpiralLSTM(nn.Module):
    """Compact LSTM for CPU inference with dual heads (risk + momentum)."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.10,
        momentum_dim: int = 3,
    ):
        super().__init__()
        lstm_dropout = dropout if num_layers > 1 else 0.0

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=lstm_dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.shared = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.risk_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid(),
        )
        self.momentum_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, momentum_dim),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x: [batch, window, features]
        out, _ = self.lstm(x)
        h_last = self.norm(out[:, -1, :])
        shared = self.shared(h_last)

        refined_risk_score = self.risk_head(shared).squeeze(-1)
        momentum_vector = self.momentum_head(shared)
        return {
            "refined_risk_score": refined_risk_score,
            "momentum_vector": momentum_vector,
        }


class SpecialistStackFeatureBuilder:
    """Build specialist outputs used as stacked sequence features.

    Supports two modes:
    1) transform: inference-time, using pre-trained frozen specialist models.
    2) transform_oof: training-time, group-based out-of-fold specialist precompute.
    """

    def __init__(self, models_dir: Path, n_splits: int = 5):
        self.models_dir = Path(models_dir)
        self.n_splits = n_splits
        self.models = {}
        self._load_models()

        self.safe_numeric_features = [
            "amount", "year", "month", "day", "day_of_week", "hour",
            "is_weekend", "quarter", "is_recurring", "is_essential",
            "is_round_number", "is_impulse", "time_since_last",
            "daily_transaction_count",
        ]
        self.safe_categorical_features = [
            "category", "payment_method", "location", "age_group", "income_level",
        ]

    def _load_if_exists(self, filename: str):
        path = self.models_dir / filename
        return joblib.load(path) if path.exists() else None

    def _load_models(self) -> None:
        self.models["persona"] = self._load_if_exists("persona_classifier.joblib")
        self.models["overspending"] = self._load_if_exists("overspending_predictor.joblib")
        self.models["trend"] = self._load_if_exists("trend_analyzer.joblib")
        self.models["bias"] = self._load_if_exists("bias_detector.joblib")
        self.models["discipline"] = self._load_if_exists("discipline_scorer.joblib")
        self.models["anomaly"] = self._load_if_exists("anomaly_detector.joblib")
        self.models["anomaly_scaler"] = self._load_if_exists("anomaly_scaler.joblib")

    @staticmethod
    def _build_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=20)),
            ]
        )
        return ColumnTransformer(
            transformers=[
                ("num", num_pipe, num_cols),
                ("cat", cat_pipe, cat_cols),
            ],
            remainder="drop",
        )

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, -60, 60)
        return 1.0 / (1.0 + np.exp(-x))

    def _create_future_overspending_labels(
        self,
        df: pd.DataFrame,
        lookahead_days: int = 7,
        history_days: int = 28,
        overspend_buffer: float = 0.15,
    ) -> pd.Series:
        work = df[["user_id", "date", "amount"]].copy()
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
        work = work.dropna(subset=["date"]) 
        work["date_only"] = work["date"].dt.normalize()
        work["amount"] = pd.to_numeric(work["amount"], errors="coerce").fillna(0.0)

        daily = work.groupby(["user_id", "date_only"], as_index=False)["amount"].sum()
        if daily.empty:
            return pd.Series(np.zeros(len(df), dtype=np.int32), index=df.index)

        out_frames = []
        min_history = max(lookahead_days, 7)
        for user_id, group in daily.groupby("user_id", sort=False):
            spending = group.set_index("date_only")["amount"].sort_index()
            full_idx = pd.date_range(spending.index.min(), spending.index.max(), freq="D")
            spending = spending.reindex(full_idx, fill_value=0.0)

            future_window = (
                spending.iloc[::-1]
                .rolling(window=lookahead_days, min_periods=1)
                .sum()
                .iloc[::-1]
                .shift(-1)
                .fillna(0.0)
            )
            baseline = spending.shift(1).rolling(window=history_days, min_periods=min_history).mean() * lookahead_days
            baseline = baseline.fillna(float(spending.mean() * lookahead_days))
            label = (future_window > (baseline * (1 + overspend_buffer))).astype(int)

            out_frames.append(pd.DataFrame({"user_id": user_id, "date_only": label.index, "label": label.values}))

        labels_df = pd.concat(out_frames, ignore_index=True)
        merged = df.copy()
        merged["date_only"] = pd.to_datetime(merged["date"], errors="coerce").dt.normalize()
        merged = merged.merge(labels_df, on=["user_id", "date_only"], how="left")
        return merged["label"].fillna(0).astype(int)

    def _create_future_bias_labels(
        self,
        df: pd.DataFrame,
        lookahead_days: int = 7,
        history_days: int = 28,
        event_buffer: float = 0.10,
    ) -> pd.Series:
        work = df[["user_id", "date", "is_round_number", "is_impulse"]].copy()
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
        work = work.dropna(subset=["date"])
        work["date_only"] = work["date"].dt.normalize()
        work["is_round_number"] = pd.to_numeric(work["is_round_number"], errors="coerce").fillna(0)
        work["is_impulse"] = pd.to_numeric(work["is_impulse"], errors="coerce").fillna(0)
        work["bias_event"] = ((work["is_round_number"] == 1) | (work["is_impulse"] == 1)).astype(int)

        daily = work.groupby(["user_id", "date_only"], as_index=False)["bias_event"].sum()
        if daily.empty:
            return pd.Series(np.zeros(len(df), dtype=np.int32), index=df.index)

        out_frames = []
        min_history = max(lookahead_days, 7)
        for user_id, group in daily.groupby("user_id", sort=False):
            events = group.set_index("date_only")["bias_event"].sort_index()
            full_idx = pd.date_range(events.index.min(), events.index.max(), freq="D")
            events = events.reindex(full_idx, fill_value=0.0)

            future_window = (
                events.iloc[::-1]
                .rolling(window=lookahead_days, min_periods=1)
                .sum()
                .iloc[::-1]
                .shift(-1)
                .fillna(0.0)
            )
            baseline = events.shift(1).rolling(window=history_days, min_periods=min_history).mean() * lookahead_days
            baseline = baseline.fillna(float(events.mean() * lookahead_days))
            label = (future_window > (baseline * (1 + event_buffer))).astype(int)

            out_frames.append(pd.DataFrame({"user_id": user_id, "date_only": label.index, "label": label.values}))

        labels_df = pd.concat(out_frames, ignore_index=True)
        merged = df.copy()
        merged["date_only"] = pd.to_datetime(merged["date"], errors="coerce").dt.normalize()
        merged = merged.merge(labels_df, on=["user_id", "date_only"], how="left")
        return merged["label"].fillna(0).astype(int)

    def _create_trend_labels(self, df: pd.DataFrame) -> pd.Series:
        work = df[["user_id", "date", "amount"]].copy()
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
        work = work.dropna(subset=["date"]).sort_values(["user_id", "date"])
        work["amount"] = pd.to_numeric(work["amount"], errors="coerce").fillna(0.0)
        next_amount = work.groupby("user_id")["amount"].shift(-1)
        labels = (next_amount > work["amount"]).astype(float).fillna(0).astype(np.int32)
        out = pd.Series(np.zeros(len(df), dtype=np.int32), index=df.index)
        out.loc[work.index] = labels.values
        return out

    def _create_discipline_target(self, df: pd.DataFrame) -> pd.Series:
        essential = pd.to_numeric(df.get("is_essential", 0.0), errors="coerce").fillna(0.0).clip(0, 1)
        impulse = pd.to_numeric(df.get("is_impulse", 0.0), errors="coerce").fillna(0.0).clip(0, 1)
        recurring = pd.to_numeric(df.get("is_recurring", 0.0), errors="coerce").fillna(0.0).clip(0, 1)
        anomaly = pd.to_numeric(df.get("is_anomaly", 0.0), errors="coerce").fillna(0.0).clip(0, 1)
        weekend = pd.to_numeric(df.get("is_weekend", 0.0), errors="coerce").fillna(0.0).clip(0, 1)

        score = (
            30.0 * essential
            + 25.0 * (1.0 - impulse)
            + 20.0 * recurring
            + 15.0 * (1.0 - anomaly)
            + 10.0 * (1.0 - weekend)
        ).clip(0, 100)
        return (score / 100.0).astype(np.float32)

    @staticmethod
    def _align_probs(
        probs: np.ndarray,
        model_classes: np.ndarray,
        all_classes: List,
    ) -> np.ndarray:
        aligned = np.zeros((probs.shape[0], len(all_classes)), dtype=np.float32)
        class_to_col = {c: i for i, c in enumerate(all_classes)}
        for src_idx, cls in enumerate(model_classes):
            if cls in class_to_col:
                aligned[:, class_to_col[cls]] = probs[:, src_idx]
        return aligned

    @staticmethod
    def _predict_proba_safe(model, x: pd.DataFrame) -> np.ndarray:
        if model is None:
            return np.zeros((len(x), 1), dtype=np.float32)
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(x)
            return np.asarray(probs, dtype=np.float32)

        pred = model.predict(x)
        pred = np.asarray(pred, dtype=np.float32).reshape(-1, 1)
        return pred

    @staticmethod
    def _predict_safe(model, x: pd.DataFrame) -> np.ndarray:
        if model is None:
            return np.zeros((len(x), 1), dtype=np.float32)
        pred = model.predict(x)
        return np.asarray(pred, dtype=np.float32).reshape(-1, 1)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        stacked = pd.DataFrame(index=df.index)

        persona_probs = self._predict_proba_safe(self.models["persona"], df)
        for i in range(persona_probs.shape[1]):
            stacked[f"persona_prob_{i}"] = persona_probs[:, i]

        risk_probs = self._predict_proba_safe(self.models["overspending"], df)
        stacked["overspending_prob"] = risk_probs[:, -1]

        trend_probs = self._predict_proba_safe(self.models["trend"], df)
        stacked["trend_up_prob"] = trend_probs[:, -1]

        bias_probs = self._predict_proba_safe(self.models["bias"], df)
        for i in range(bias_probs.shape[1]):
            stacked[f"bias_prob_{i}"] = bias_probs[:, i]

        discipline_model = self.models["discipline"]
        if discipline_model is not None and hasattr(discipline_model, "predict_proba"):
            disc_probs = np.asarray(discipline_model.predict_proba(df), dtype=np.float32)
            if disc_probs.shape[1] > 1:
                stacked["discipline_score_norm"] = disc_probs[:, 1]
            else:
                stacked["discipline_score_norm"] = disc_probs[:, 0]
        else:
            discipline_pred = self._predict_safe(discipline_model, df)
            # Fallback for legacy regression discipline model outputs in [0, 100].
            discipline_norm = np.clip(discipline_pred[:, 0] / 100.0, 0.0, 1.0)
            stacked["discipline_score_norm"] = discipline_norm

        anomaly_model = self.models["anomaly"]
        anomaly_scaler = self.models["anomaly_scaler"]
        if anomaly_model is not None and anomaly_scaler is not None:
            anomaly_cols = [
                c
                for c in [
                    "amount",
                    "hour",
                    "day_of_week",
                    "is_weekend",
                    "time_since_last",
                    "daily_transaction_count",
                    "amount_zscore",
                    "merchant_frequency",
                ]
                if c in df.columns
            ]
            if anomaly_cols:
                x_anomaly = df[anomaly_cols].fillna(0.0)
                x_scaled = anomaly_scaler.transform(x_anomaly)
                decision = anomaly_model.decision_function(x_scaled)
                stacked["anomaly_confidence"] = np.clip((decision + 1.0) / 2.0, 0.0, 1.0)
            else:
                stacked["anomaly_confidence"] = 0.5
        else:
            stacked["anomaly_confidence"] = 0.5

        return stacked.fillna(0.0)

    def transform_oof(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate OOF specialist outputs using GroupKFold by user_id."""
        base = df.copy()
        base["date"] = pd.to_datetime(base["date"], errors="coerce")

        num_cols = [c for c in self.safe_numeric_features if c in base.columns]
        cat_cols = [c for c in self.safe_categorical_features if c in base.columns]
        clf_cols = num_cols + cat_cols

        trend_cols = [
            c
            for c in [
                "amount", "day_of_week", "hour", "is_weekend", "time_since_last",
                "daily_transaction_count", "amount_zscore", "essential_ratio", "weekend_spending_ratio",
            ]
            if c in base.columns
        ]
        anomaly_cols = [
            c
            for c in [
                "amount", "hour", "day_of_week", "is_weekend", "time_since_last",
                "daily_transaction_count", "amount_zscore", "merchant_frequency",
            ]
            if c in base.columns
        ]

        persona_y = base.get("user_persona", pd.Series([None] * len(base), index=base.index)).fillna("unknown")
        persona_mask = persona_y != "unknown"
        persona_classes = sorted(persona_y[persona_mask].unique().tolist())
        if not persona_classes:
            persona_classes = ["unknown"]

        overspending_y = self._create_future_overspending_labels(base)
        bias_y = self._create_future_bias_labels(base)
        trend_y = self._create_trend_labels(base)
        discipline_y = self._create_discipline_target(base)

        stacked = pd.DataFrame(index=base.index)
        for i in range(len(persona_classes)):
            stacked[f"persona_prob_{i}"] = 0.0
        stacked["overspending_prob"] = 0.0
        stacked["trend_up_prob"] = 0.0
        stacked["bias_prob_0"] = 0.0
        stacked["bias_prob_1"] = 0.0
        stacked["discipline_score_norm"] = 0.0
        stacked["anomaly_confidence"] = 0.5

        user_count = base["user_id"].astype(str).nunique()
        fold_count = min(self.n_splits, user_count)
        if fold_count < 2:
            return self.transform(df)

        gkf = GroupKFold(n_splits=fold_count)
        groups = base["user_id"].astype(str)

        for train_idx, val_idx in gkf.split(base, groups=groups):
            tr = base.iloc[train_idx]
            va = base.iloc[val_idx]

            x_train_clf = tr[clf_cols].copy().fillna(0.0)
            x_val_clf = va[clf_cols].copy().fillna(0.0)

            # Persona OOF probabilities
            tr_persona_mask = persona_mask.iloc[train_idx]
            if tr_persona_mask.sum() >= 100 and len(set(persona_y.iloc[train_idx][tr_persona_mask])) > 1:
                persona_pipe = Pipeline(
                    [
                        ("pre", self._build_preprocessor(num_cols, cat_cols)),
                        (
                            "clf",
                            RandomForestClassifier(
                                n_estimators=80,
                                max_depth=12,
                                min_samples_split=10,
                                random_state=42,
                                n_jobs=2,
                                class_weight="balanced",
                            ),
                        ),
                    ]
                )
                persona_pipe.fit(x_train_clf.loc[tr_persona_mask], persona_y.iloc[train_idx][tr_persona_mask])
                persona_probs = persona_pipe.predict_proba(x_val_clf)
                aligned = self._align_probs(persona_probs, persona_pipe.named_steps["clf"].classes_, persona_classes)
                for i in range(aligned.shape[1]):
                    stacked.loc[va.index, f"persona_prob_{i}"] = aligned[:, i]

            # Overspending OOF probabilities
            y_over_tr = overspending_y.iloc[train_idx]
            if y_over_tr.nunique() > 1:
                over_pipe = Pipeline(
                    [
                        ("pre", self._build_preprocessor(num_cols, cat_cols)),
                        (
                            "clf",
                            GradientBoostingClassifier(
                                n_estimators=100,
                                learning_rate=0.1,
                                max_depth=3,
                                random_state=42,
                            ),
                        ),
                    ]
                )
                over_pipe.fit(x_train_clf, y_over_tr)
                stacked.loc[va.index, "overspending_prob"] = over_pipe.predict_proba(x_val_clf)[:, 1]

            # Trend OOF probabilities
            if trend_cols:
                x_train_trend = tr[trend_cols].fillna(0.0)
                x_val_trend = va[trend_cols].fillna(0.0)
                y_trend = trend_y.iloc[train_idx]
                if y_trend.nunique() > 1:
                    trend_scaler = StandardScaler()
                    x_train_trend = trend_scaler.fit_transform(x_train_trend)
                    x_val_trend = trend_scaler.transform(x_val_trend)
                    trend_model = LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)
                    trend_model.fit(x_train_trend, y_trend)
                    stacked.loc[va.index, "trend_up_prob"] = trend_model.predict_proba(x_val_trend)[:, 1]

            # Bias OOF probabilities (full binary vector)
            y_bias_tr = bias_y.iloc[train_idx]
            if y_bias_tr.nunique() > 1:
                bias_pipe = Pipeline(
                    [
                        ("pre", self._build_preprocessor(num_cols, cat_cols)),
                        (
                            "clf",
                            RandomForestClassifier(
                                n_estimators=80,
                                max_depth=10,
                                min_samples_split=10,
                                random_state=42,
                                n_jobs=2,
                                class_weight="balanced",
                            ),
                        ),
                    ]
                )
                bias_pipe.fit(x_train_clf, y_bias_tr)
                bias_prob = bias_pipe.predict_proba(x_val_clf)
                if bias_prob.shape[1] == 1:
                    stacked.loc[va.index, "bias_prob_0"] = 1.0 - bias_prob[:, 0]
                    stacked.loc[va.index, "bias_prob_1"] = bias_prob[:, 0]
                else:
                    stacked.loc[va.index, "bias_prob_0"] = bias_prob[:, 0]
                    stacked.loc[va.index, "bias_prob_1"] = bias_prob[:, 1]

            # Discipline OOF continuous score
            y_disc_tr = discipline_y.iloc[train_idx]
            disc_pipe = Pipeline(
                [
                    ("pre", self._build_preprocessor(num_cols, cat_cols)),
                    (
                        "reg",
                        RandomForestRegressor(
                            n_estimators=80,
                            max_depth=10,
                            min_samples_split=5,
                            random_state=42,
                            n_jobs=2,
                        ),
                    ),
                ]
            )
            disc_pipe.fit(x_train_clf, y_disc_tr)
            disc_pred = disc_pipe.predict(x_val_clf)
            stacked.loc[va.index, "discipline_score_norm"] = np.clip(disc_pred, 0.0, 1.0)

            # Anomaly OOF confidence
            if anomaly_cols:
                x_train_an = tr[anomaly_cols].fillna(0.0)
                x_val_an = va[anomaly_cols].fillna(0.0)
                an_scaler = StandardScaler()
                x_train_an_scaled = an_scaler.fit_transform(x_train_an)
                x_val_an_scaled = an_scaler.transform(x_val_an)
                an_model = IsolationForest(
                    n_estimators=80,
                    contamination=0.02,
                    random_state=42,
                    n_jobs=2,
                )
                an_model.fit(x_train_an_scaled)
                an_score = an_model.decision_function(x_val_an_scaled)
                stacked.loc[va.index, "anomaly_confidence"] = np.clip((an_score + 1.0) / 2.0, 0.0, 1.0)

        return stacked.fillna(0.0)


class SequenceGenerator:
    """Converts user-centric transaction stream to fixed-size sequences (window=10)."""

    def __init__(self, config: HybridConfig):
        self.config = config

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, -60, 60)
        return 1.0 / (1.0 + np.exp(-x))

    def build_spiral_risk_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create continuous risk target in [0,1] using future 7-day behavior.

        Spiral logic:
        - discipline_drop > 20%
        - cumulative non-essential spending > 40% of remaining monthly budget
        """
        work = df[["user_id", "date", "amount", "is_essential", "is_impulse"]].copy()
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
        work = work.dropna(subset=["date"]).sort_values(["user_id", "date"])
        work["date_only"] = work["date"].dt.normalize()

        daily = (
            work.assign(non_essential_amount=work["amount"] * (1 - work["is_essential"].fillna(0)))
            .groupby(["user_id", "date_only"], as_index=False)
            .agg(
                amount=("amount", "sum"),
                non_essential_amount=("non_essential_amount", "sum"),
                impulse_rate=("is_impulse", "mean"),
                essential_rate=("is_essential", "mean"),
            )
        )

        rows = []
        for user_id, g in daily.groupby("user_id", sort=False):
            g = g.sort_values("date_only").set_index("date_only")
            idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
            g = g.reindex(idx, fill_value=0.0)

            # Behavior proxy for discipline in [0, 100]
            discipline_proxy = (
                100.0
                * (
                    0.55 * g["essential_rate"].clip(0, 1)
                    + 0.45 * (1.0 - g["impulse_rate"].clip(0, 1))
                )
            )

            # Future discipline average and drop ratio.
            future_disc = (
                discipline_proxy.iloc[::-1]
                .rolling(window=self.config.horizon_days, min_periods=1)
                .mean()
                .iloc[::-1]
                .shift(-1)
            )
            disc_drop_ratio = ((discipline_proxy - future_disc) / discipline_proxy.clip(lower=1.0)).fillna(0.0)

            # Monthly budget proxy from trailing 30-day spend (+10% headroom)
            trailing_30 = g["amount"].rolling(window=30, min_periods=7).sum()
            monthly_budget = trailing_30.shift(1).fillna(trailing_30.median()) * 1.10
            spent_to_date = g["amount"].rolling(window=30, min_periods=1).sum()
            remaining_budget = (monthly_budget - spent_to_date).clip(lower=1.0)

            future_non_essential = (
                g["non_essential_amount"]
                .iloc[::-1]
                .rolling(window=self.config.horizon_days, min_periods=1)
                .sum()
                .iloc[::-1]
                .shift(-1)
                .fillna(0.0)
            )
            non_essential_budget_ratio = (future_non_essential / remaining_budget).fillna(0.0)

            # Continuous risk around required trigger thresholds.
            disc_signal = self._sigmoid((disc_drop_ratio - 0.20) / 0.08)
            budget_signal = self._sigmoid((non_essential_budget_ratio - 0.40) / 0.12)
            risk = np.clip(0.55 * disc_signal + 0.45 * budget_signal, 0.0, 1.0)

            rows.append(
                pd.DataFrame(
                    {
                        "user_id": user_id,
                        "date_only": g.index,
                        "spiral_risk_score": risk.astype(np.float32),
                    }
                )
            )

        label_df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["user_id", "date_only", "spiral_risk_score"])

        out = df.copy()
        out["date_only"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
        out = out.merge(label_df, on=["user_id", "date_only"], how="left")
        out["spiral_risk_score"] = out["spiral_risk_score"].fillna(0.0).astype(np.float32)
        out = out.drop(columns=["date_only"])
        return out

    @staticmethod
    def _compute_momentum_target(seq_df: pd.DataFrame) -> np.ndarray:
        """Three directional momentum components in [-1, 1]."""
        n = len(seq_df)
        if n <= 1:
            return np.zeros(3, dtype=np.float32)

        t = np.arange(n, dtype=np.float32)

        amount = seq_df["amount"].to_numpy(dtype=np.float32)
        amount_slope = np.polyfit(t, amount, deg=1)[0] / (np.std(amount) + 1e-6)

        non_essential = (amount * (1 - seq_df["is_essential"].to_numpy(dtype=np.float32))).astype(np.float32)
        non_essential_slope = np.polyfit(t, non_essential, deg=1)[0] / (np.std(non_essential) + 1e-6)

        risk_proxy = seq_df.get("overspending_prob", pd.Series(np.zeros(n))).to_numpy(dtype=np.float32)
        risk_slope = np.polyfit(t, risk_proxy, deg=1)[0] / (np.std(risk_proxy) + 1e-6)

        momentum = np.tanh(np.array([amount_slope, non_essential_slope, risk_slope], dtype=np.float32))
        return momentum

    def generate(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        scaler: StandardScaler,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        """Build fixed-window padded sequences per user.

        Returns:
        - X: [N, window, F]
        - y_risk: [N]
        - y_momentum: [N, 3]
        - meta: row-level metadata for each sequence endpoint
        """
        work = df.copy()
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
        work = work.dropna(subset=["user_id", "date"]).sort_values(["user_id", "date"])

        feat_matrix = scaler.transform(work[feature_cols].fillna(0.0))
        work_features = pd.DataFrame(feat_matrix, columns=feature_cols, index=work.index)

        sequences = []
        risk_targets = []
        momentum_targets = []
        meta_rows = []

        for user_id, user_idx in work.groupby("user_id", sort=False).groups.items():
            user_df = work.loc[user_idx].sort_values("date")
            user_feat = work_features.loc[user_df.index].to_numpy(dtype=np.float32)

            for end in range(len(user_df)):
                start = max(0, end - self.config.window_size + 1)
                x_slice = user_feat[start : end + 1]

                if len(x_slice) < self.config.window_size:
                    pad_len = self.config.window_size - len(x_slice)
                    pad = np.zeros((pad_len, x_slice.shape[1]), dtype=np.float32)
                    x_slice = np.vstack([pad, x_slice])

                seq_df = user_df.iloc[start : end + 1]
                y_risk = float(user_df.iloc[end]["spiral_risk_score"])
                y_momentum = self._compute_momentum_target(seq_df)

                sequences.append(x_slice)
                risk_targets.append(y_risk)
                momentum_targets.append(y_momentum)
                meta_rows.append(
                    {
                        "user_id": user_id,
                        "date": user_df.iloc[end]["date"],
                        "row_index": int(user_df.index[end]),
                    }
                )

        x = np.asarray(sequences, dtype=np.float32)
        y_risk = np.asarray(risk_targets, dtype=np.float32)
        y_momentum = np.asarray(momentum_targets, dtype=np.float32)
        meta = pd.DataFrame(meta_rows)
        return x, y_risk, y_momentum, meta


class SpiralLSTMTrainer:
    def __init__(
        self,
        config: HybridConfig,
        models_dir: Path,
        raw_feature_cols: List[str],
        use_oof_specialists: bool = True,
        oof_splits: int = 5,
    ):
        self.config = config
        self.models_dir = Path(models_dir)
        self.raw_feature_cols = raw_feature_cols

        self.use_oof_specialists = use_oof_specialists
        self.stack_builder = SpecialistStackFeatureBuilder(self.models_dir, n_splits=oof_splits)
        self.generator = SequenceGenerator(config)

        self.scaler = StandardScaler()
        self.feature_cols: List[str] = []
        self.model: SpendingSpiralLSTM | None = None

    def _build_hybrid_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        base = df.copy()

        available_raw = [c for c in self.raw_feature_cols if c in base.columns]
        base_raw = base[available_raw].copy().fillna(0.0)

        if self.use_oof_specialists:
            specialist = self.stack_builder.transform_oof(base)
        else:
            specialist = self.stack_builder.transform(base)
        hybrid = pd.concat([base_raw, specialist], axis=1)

        # Preserve keys for sequence generation.
        hybrid["user_id"] = base["user_id"].values
        hybrid["date"] = pd.to_datetime(base["date"], errors="coerce")
        hybrid["amount"] = pd.to_numeric(base.get("amount", 0.0), errors="coerce").fillna(0.0)
        hybrid["is_essential"] = pd.to_numeric(base.get("is_essential", 0.0), errors="coerce").fillna(0.0)
        hybrid["spiral_risk_score"] = base["spiral_risk_score"].values
        return hybrid

    def _split_users(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        groups = df["user_id"].astype(str)
        idx = np.arange(len(df))
        train_idx, val_idx = next(splitter.split(idx, groups=groups))
        return df.iloc[train_idx].copy(), df.iloc[val_idx].copy()

    def _fit_scaler(self, train_hybrid: pd.DataFrame) -> None:
        drop_cols = {"user_id", "date", "spiral_risk_score"}
        self.feature_cols = [c for c in train_hybrid.columns if c not in drop_cols]
        self.scaler.fit(train_hybrid[self.feature_cols].fillna(0.0))

    def _make_loader(self, x: np.ndarray, y_risk: np.ndarray, y_momentum: np.ndarray, shuffle: bool) -> DataLoader:
        ds = SequenceDataset(x, y_risk, y_momentum)
        return DataLoader(ds, batch_size=self.config.batch_size, shuffle=shuffle)

    @staticmethod
    def _threshold_sweep_balanced_correctness(
        y_true: np.ndarray,
        y_score: np.ndarray,
        start: float = 0.10,
        end: float = 0.90,
        step: float = 0.01,
        min_recall: float = 0.20,
        min_f1: float = 0.15,
    ) -> Dict[str, float]:
        thresholds = np.arange(start, end + 1e-9, step)
        candidates = []

        for threshold in thresholds:
            y_pred = (y_score >= threshold).astype(int)
            acc = accuracy_score(y_true, y_pred)
            rec = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            bal = balanced_accuracy_score(y_true, y_pred)
            selection_score = 0.6 * bal + 0.4 * f1
            candidates.append(
                {
                    "threshold": float(threshold),
                    "accuracy": float(acc),
                    "recall": float(rec),
                    "f1_score": float(f1),
                    "balanced_accuracy": float(bal),
                    "selection_score": float(selection_score),
                }
            )

        feasible = [c for c in candidates if c["recall"] >= min_recall and c["f1_score"] >= min_f1]
        pool = feasible if feasible else candidates
        best = max(pool, key=lambda c: (c["selection_score"], c["balanced_accuracy"], c["f1_score"], c["accuracy"]))
        best["guardrail_applied"] = bool(feasible)
        return best

    def _evaluate(self, loader: DataLoader, device: torch.device) -> Dict[str, float]:
        assert self.model is not None
        self.model.eval()

        bce = nn.BCELoss()
        mse = nn.MSELoss()

        total_loss = 0.0
        n = 0
        risk_true = []
        risk_pred = []
        with torch.no_grad():
            for x, y_risk, y_momentum in loader:
                x = x.to(device)
                y_risk = y_risk.to(device)
                y_momentum = y_momentum.to(device)

                out = self.model(x)
                loss_risk = bce(out["refined_risk_score"], y_risk)
                loss_momentum = mse(out["momentum_vector"], y_momentum)
                loss = 0.8 * loss_risk + 0.2 * loss_momentum

                total_loss += float(loss.item()) * len(x)
                n += len(x)
                risk_true.append(y_risk.cpu().numpy())
                risk_pred.append(out["refined_risk_score"].cpu().numpy())

        y_true = np.concatenate(risk_true) if risk_true else np.array([], dtype=np.float32)
        y_score = np.concatenate(risk_pred) if risk_pred else np.array([], dtype=np.float32)
        if len(y_true) == 0:
            return {
                "loss": 0.0,
                "risk_mse": 0.0,
                "risk_accuracy": 0.0,
                "risk_recall": 0.0,
                "risk_f1": 0.0,
                "best_threshold": self.config.risk_threshold,
                "best_selection_score": 0.0,
                "best_risk_accuracy": 0.0,
                "best_risk_recall": 0.0,
                "best_risk_f1": 0.0,
                "best_balanced_accuracy": 0.0,
                "threshold_guardrail_applied": False,
            }

        y_true_bin = (y_true >= self.config.risk_threshold).astype(int)
        y_pred_bin = (y_score >= self.config.risk_threshold).astype(int)
        risk_mse = mean_squared_error(y_true, y_score)
        risk_accuracy = float(accuracy_score(y_true_bin, y_pred_bin))
        risk_recall = float(recall_score(y_true_bin, y_pred_bin, zero_division=0))
        risk_f1 = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))

        threshold_best = self._threshold_sweep_balanced_correctness(
            y_true_bin,
            y_score,
            start=0.10,
            end=0.90,
            step=0.01,
            min_recall=0.20,
            min_f1=0.15,
        )

        return {
            "loss": total_loss / max(1, n),
            "risk_mse": float(risk_mse),
            "risk_accuracy": risk_accuracy,
            "risk_recall": risk_recall,
            "risk_f1": risk_f1,
            "best_threshold": float(threshold_best["threshold"]),
            "best_selection_score": float(threshold_best["selection_score"]),
            "best_risk_accuracy": float(threshold_best["accuracy"]),
            "best_risk_recall": float(threshold_best["recall"]),
            "best_risk_f1": float(threshold_best["f1_score"]),
            "best_balanced_accuracy": float(threshold_best["balanced_accuracy"]),
            "threshold_guardrail_applied": bool(threshold_best["guardrail_applied"]),
        }

    def prepare_sequences(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        work = self.generator.build_spiral_risk_target(df)
        hybrid = self._build_hybrid_frame(work)

        train_df, val_df = self._split_users(hybrid)
        self._fit_scaler(train_df)

        x_train, y_train, m_train, _ = self.generator.generate(train_df, self.feature_cols, self.scaler)
        x_val, y_val, m_val, _ = self.generator.generate(val_df, self.feature_cols, self.scaler)

        return {
            "x_train": x_train,
            "y_train": y_train,
            "m_train": m_train,
            "x_val": x_val,
            "y_val": y_val,
            "m_val": m_val,
        }

    def train_from_sequences(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        m_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        m_val: np.ndarray,
    ) -> Dict[str, float]:

        self.model = SpendingSpiralLSTM(
            input_dim=x_train.shape[-1],
            hidden_size=self.config.hidden_size,
            num_layers=self.config.num_layers,
            dropout=self.config.dropout,
            momentum_dim=self.config.momentum_dim,
        )

        device = torch.device("cpu")
        self.model.to(device)

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        bce = nn.BCELoss()
        mse = nn.MSELoss()

        train_loader = self._make_loader(x_train, y_train, m_train, shuffle=True)
        val_loader = self._make_loader(x_val, y_val, m_val, shuffle=False)

        best_val = float("inf")
        best_score = -1.0
        best_eval = {
            "risk_mse": None,
            "risk_accuracy": None,
            "risk_recall": None,
            "risk_f1": None,
            "best_threshold": self.config.risk_threshold,
            "best_selection_score": None,
            "best_risk_accuracy": None,
            "best_risk_recall": None,
            "best_risk_f1": None,
            "best_balanced_accuracy": None,
            "threshold_guardrail_applied": False,
        }
        best_state = None

        for _ in range(self.config.epochs):
            self.model.train()
            for x, y_risk, y_momentum in train_loader:
                x = x.to(device)
                y_risk = y_risk.to(device)
                y_momentum = y_momentum.to(device)

                out = self.model(x)
                loss_risk = bce(out["refined_risk_score"], y_risk)
                loss_momentum = mse(out["momentum_vector"], y_momentum)
                loss = 0.8 * loss_risk + 0.2 * loss_momentum

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

            val_metrics = self._evaluate(val_loader, device)
            candidate_score = float(val_metrics.get("best_selection_score", 0.0))
            if (candidate_score > best_score) or (
                candidate_score == best_score and val_metrics["loss"] < best_val
            ):
                best_score = candidate_score
                best_val = val_metrics["loss"]
                best_eval = {
                    "risk_mse": val_metrics.get("risk_mse"),
                    "risk_accuracy": val_metrics.get("risk_accuracy"),
                    "risk_recall": val_metrics.get("risk_recall"),
                    "risk_f1": val_metrics.get("risk_f1"),
                    "best_threshold": val_metrics.get("best_threshold"),
                    "best_selection_score": val_metrics.get("best_selection_score"),
                    "best_risk_accuracy": val_metrics.get("best_risk_accuracy"),
                    "best_risk_recall": val_metrics.get("best_risk_recall"),
                    "best_risk_f1": val_metrics.get("best_risk_f1"),
                    "best_balanced_accuracy": val_metrics.get("best_balanced_accuracy"),
                    "threshold_guardrail_applied": val_metrics.get("threshold_guardrail_applied", False),
                }
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

        if best_state is not None:
            self.model.load_state_dict(best_state)

        # Lock inference threshold to the best validation threshold.
        if best_eval.get("best_threshold") is not None:
            self.config.risk_threshold = float(best_eval["best_threshold"])

        return {
            "val_loss": float(best_val),
            "val_risk_mse": float(best_eval["risk_mse"]) if best_eval["risk_mse"] is not None else None,
            "val_selection_score": float(best_eval["best_selection_score"]) if best_eval["best_selection_score"] is not None else None,
            "val_risk_accuracy": float(best_eval["best_risk_accuracy"]) if best_eval["best_risk_accuracy"] is not None else None,
            "val_risk_accuracy_fixed": float(best_eval["risk_accuracy"]) if best_eval["risk_accuracy"] is not None else None,
            "val_risk_recall_fixed": float(best_eval["risk_recall"]) if best_eval["risk_recall"] is not None else None,
            "val_risk_f1_fixed": float(best_eval["risk_f1"]) if best_eval["risk_f1"] is not None else None,
            "val_best_threshold": float(best_eval["best_threshold"]) if best_eval["best_threshold"] is not None else None,
            "val_risk_recall": float(best_eval["best_risk_recall"]) if best_eval["best_risk_recall"] is not None else None,
            "val_risk_f1": float(best_eval["best_risk_f1"]) if best_eval["best_risk_f1"] is not None else None,
            "val_balanced_accuracy": float(best_eval["best_balanced_accuracy"]) if best_eval["best_balanced_accuracy"] is not None else None,
            "threshold_guardrail_applied": bool(best_eval.get("threshold_guardrail_applied", False)),
            "input_dim": int(x_train.shape[-1]),
            "train_sequences": int(len(x_train)),
            "val_sequences": int(len(x_val)),
            "oof_specialists": self.use_oof_specialists,
            "oof_splits": int(self.stack_builder.n_splits),
        }

    def train(self, df: pd.DataFrame) -> Dict[str, float]:
        prepared = self.prepare_sequences(df)
        return self.train_from_sequences(
            x_train=prepared["x_train"],
            y_train=prepared["y_train"],
            m_train=prepared["m_train"],
            x_val=prepared["x_val"],
            y_val=prepared["y_val"],
            m_val=prepared["m_val"],
        )

    def save(self, model_path: Path, metadata_path: Path) -> None:
        if self.model is None:
            raise RuntimeError("Model not trained")

        model_path = Path(model_path)
        metadata_path = Path(metadata_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(self.model.state_dict(), model_path)

        payload = {
            "config": self.config.__dict__,
            "feature_cols": self.feature_cols,
            "scaler": self.scaler,
        }
        joblib.dump(payload, metadata_path)

    def predict(self, x_sequence: np.ndarray) -> Dict[str, np.ndarray]:
        """Inference helper for FastAPI integration.

        Args:
            x_sequence: shape [batch, window_size, feature_dim]
        """
        if self.model is None:
            raise RuntimeError("Model not trained/loaded")

        self.model.eval()
        x = torch.tensor(x_sequence, dtype=torch.float32)
        with torch.no_grad():
            out = self.model(x)
            risk = out["refined_risk_score"].cpu().numpy()
            momentum = out["momentum_vector"].cpu().numpy()

        spiral_detected = risk >= self.config.risk_threshold
        return {
            "refined_risk_score": risk,
            "momentum_vector": momentum,
            "spiral_detected": spiral_detected,
        }
