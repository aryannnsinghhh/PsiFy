"""Train PsyFi hybrid LSTM model for spending spiral detection."""

from pathlib import Path
import sys
import json

import pandas as pd
from loguru import logger

# Ensure project-root imports work when launching from scripts/.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_models.training.hybrid_lstm import HybridConfig, SpiralLSTMTrainer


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


def build_tuning_configs() -> list[tuple[str, HybridConfig]]:
    return [
        (
            "baseline_64h",
            HybridConfig(
                window_size=10,
                horizon_days=7,
                batch_size=128,
                hidden_size=64,
                num_layers=1,
                dropout=0.10,
                learning_rate=1e-3,
                weight_decay=1e-4,
                epochs=14,
                risk_threshold=0.65,
                momentum_dim=3,
            ),
        ),
        (
            "wider_96h",
            HybridConfig(
                window_size=10,
                horizon_days=7,
                batch_size=128,
                hidden_size=96,
                num_layers=1,
                dropout=0.10,
                learning_rate=8e-4,
                weight_decay=1e-4,
                epochs=18,
                risk_threshold=0.65,
                momentum_dim=3,
            ),
        ),
        (
            "deeper_2layer",
            HybridConfig(
                window_size=10,
                horizon_days=7,
                batch_size=128,
                hidden_size=96,
                num_layers=2,
                dropout=0.20,
                learning_rate=7e-4,
                weight_decay=2e-4,
                epochs=20,
                risk_threshold=0.65,
                momentum_dim=3,
            ),
        ),
    ]


def main() -> None:
    logger.add("logs/spiral_lstm_training.log", rotation="10 MB")

    data_path = Path("data/processed/unified_transactions.csv")
    models_dir = Path("ml_models/saved_models")

    if not data_path.exists():
        raise FileNotFoundError(f"Processed data not found: {data_path}")

    logger.info("Loading processed transaction data...")
    df = pd.read_csv(data_path, low_memory=False)

    required = {"user_id", "date", "amount", "is_essential", "is_impulse"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for spiral training: {sorted(missing)}")

    for col in RAW_FEATURE_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    tuning_configs = build_tuning_configs()
    prep_name, prep_config = tuning_configs[0]

    prep_trainer = SpiralLSTMTrainer(
        config=prep_config,
        models_dir=models_dir,
        raw_feature_cols=RAW_FEATURE_COLS,
    )

    logger.info("Preparing OOF hybrid sequences once for all tuning runs...")
    prepared = prep_trainer.prepare_sequences(df)

    best_run = None
    best_trainer = None
    run_summaries = []

    def _run_rank(m: dict) -> tuple:
        return (
            bool(m.get("threshold_guardrail_applied", False)),
            float(m.get("val_selection_score", 0.0) or 0.0),
            float(m.get("val_balanced_accuracy", 0.0) or 0.0),
            float(m.get("val_risk_f1", 0.0) or 0.0),
            float(m.get("val_risk_accuracy", 0.0) or 0.0),
            -float(m.get("val_loss", 1e9) or 1e9),
        )

    for run_name, run_config in tuning_configs:
        logger.info(f"Training hybrid LSTM run: {run_name}")
        trainer = SpiralLSTMTrainer(
            config=run_config,
            models_dir=models_dir,
            raw_feature_cols=RAW_FEATURE_COLS,
        )

        # Reuse prepared feature space/scaler to avoid recomputing OOF features repeatedly.
        trainer.feature_cols = list(prep_trainer.feature_cols)
        trainer.scaler = prep_trainer.scaler

        metrics = trainer.train_from_sequences(
            x_train=prepared["x_train"],
            y_train=prepared["y_train"],
            m_train=prepared["m_train"],
            x_val=prepared["x_val"],
            y_val=prepared["y_val"],
            m_val=prepared["m_val"],
        )
        metrics["run_name"] = run_name
        run_summaries.append(metrics)

        if best_run is None:
            best_run = metrics
            best_trainer = trainer
        else:
            if _run_rank(metrics) > _run_rank(best_run):
                best_run = metrics
                best_trainer = trainer

    if best_trainer is None or best_run is None:
        raise RuntimeError("No successful LSTM tuning run completed.")

    model_path = models_dir / "spiral_lstm.pt"
    metadata_path = models_dir / "spiral_lstm_meta.joblib"
    best_trainer.save(model_path=model_path, metadata_path=metadata_path)

    metrics_path = models_dir / "spiral_lstm_metrics.json"
    final_metrics = {
        **best_run,
        "selected_run": best_run["run_name"],
        "tuning_runs": run_summaries,
    }
    metrics_path.write_text(json.dumps(final_metrics, indent=2), encoding="utf-8")

    logger.success("Hybrid LSTM tuning complete")
    logger.info(f"Selected run: {best_run['run_name']}")
    logger.info(f"Selected val_selection_score: {best_run['val_selection_score']:.4f}")
    logger.info(f"Selected val_balanced_accuracy: {best_run['val_balanced_accuracy']:.4f}")
    logger.info(f"Selected val_risk_f1: {best_run['val_risk_f1']:.4f}")
    logger.info(f"Selected val_risk_accuracy: {best_run['val_risk_accuracy']:.4f}")
    logger.info(f"Selected threshold: {best_run['val_best_threshold']:.4f}")
    logger.info(f"Model: {model_path}")
    logger.info(f"Metadata: {metadata_path}")
    logger.info(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
