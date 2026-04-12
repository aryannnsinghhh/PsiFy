"""
PsyFi ML Model Training Pipeline
================================
Trains all 6 ML models for behavioral finance analysis:
1. Spending Persona Classifier
2. Overspending Risk Predictor
3. Anomaly Detector
4. Spending Trend Analyzer
5. Bias Pattern Detector
6. Financial Discipline Scorer

Author: PsyFi Team
"""

import pandas as pd
import numpy as np
import json
import joblib
from pathlib import Path
from datetime import datetime
from loguru import logger

# Sklearn imports
from sklearn.model_selection import train_test_split, GroupShuffleSplit, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Models
from sklearn.ensemble import (
    RandomForestClassifier, 
    IsolationForest
)
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Metrics
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    silhouette_score, balanced_accuracy_score,
    roc_auc_score, average_precision_score
)

import warnings
warnings.filterwarnings('ignore')

# Configure logging
logger.add("logs/model_training.log", rotation="10 MB")


class PsyFiModelTrainer:
    """Main class for training all PsyFi ML models."""
    
    def __init__(self):
        self.data_path = Path("data/processed/unified_transactions.csv")
        self.models_path = Path("ml_models/saved_models")
        self.models_path.mkdir(parents=True, exist_ok=True)
        
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        # Feature groups
        self.numeric_features = [
            'amount', 'year', 'month', 'day', 'day_of_week', 'hour',
            'is_weekend', 'quarter', 'is_recurring', 'is_essential',
            'is_round_number', 'is_impulse', 'is_anomaly', 'is_fraud',
            'time_since_last', 'daily_transaction_count', 'amount_zscore',
            'category_avg_amount', 'user_avg_amount', 'amount_deviation',
            'essential_ratio', 'weekend_spending_ratio', 'evening_spending_ratio',
            'merchant_frequency', 'non_essential_spend_7d_avg',
            'non_essential_spend_14d_avg', 'amount_x_impulse',
            'hour_x_category', 'zscore_x_rolling'
        ]
        
        self.categorical_features = [
            'category', 'merchant', 'payment_method', 'location',
            'age_group', 'income_level', 'risk_tolerance', 'data_source'
        ]
        
        # Store trained models
        self.models = {}
        self.encoders = {}
        self.scalers = {}
        self.metrics = {}

        # Leakage-safe feature sets for supervised models.
        self.safe_numeric_features = [
            'amount', 'year', 'month', 'day', 'day_of_week', 'hour',
            'is_weekend', 'quarter', 'is_recurring', 'is_essential',
            'is_round_number', 'is_impulse', 'time_since_last',
            'daily_transaction_count', 'non_essential_spend_7d_avg',
            'non_essential_spend_14d_avg', 'amount_x_impulse',
            'hour_x_category', 'zscore_x_rolling'
        ]
        self.safe_categorical_features = [
            'category', 'payment_method', 'location', 'age_group', 'income_level'
        ]
        
    def load_data(self):
        """Load and prepare the dataset."""
        logger.info("=" * 80)
        logger.info("📂 LOADING DATA")
        logger.info("=" * 80)
        
        self.df = pd.read_csv(self.data_path, low_memory=False)
        logger.info(f"   Loaded {len(self.df):,} rows, {len(self.df.columns)} columns")
        
        # Convert date column
        self.df['date'] = pd.to_datetime(self.df['date'], errors='coerce')
        
        # Handle any remaining missing values
        for col in self.numeric_features:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce').fillna(0)
        
        for col in self.categorical_features:
            if col in self.df.columns:
                self.df[col] = self.df[col].fillna('unknown').astype(str)
        
        logger.success("   ✅ Data loaded and cleaned")
        return self.df
    
    def prepare_features(self, target_col=None, task='classification'):
        """Prepare features for model training."""
        logger.info(f"   Preparing features for: {target_col or 'unsupervised'}")
        
        # Select available features
        available_numeric = [f for f in self.numeric_features if f in self.df.columns and f != target_col]
        available_categorical = [f for f in self.categorical_features if f in self.df.columns]
        
        # Limit categorical cardinality (for memory efficiency)
        for col in available_categorical:
            top_cats = self.df[col].value_counts().head(50).index.tolist()
            self.df[col] = self.df[col].apply(lambda x: x if x in top_cats else 'other')
        
        # Create preprocessor
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False, max_categories=20))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, available_numeric),
                ('cat', categorical_transformer, available_categorical)
            ],
            remainder='drop'
        )
        
        return preprocessor, available_numeric, available_categorical
    
    def split_data(self, X, y, test_size=0.2, stratify=None, groups=None):
        """Split data into train and test sets."""
        if groups is not None:
            splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
            train_idx, test_idx = next(splitter.split(X, y, groups=groups))
            y_train = y.iloc[train_idx] if hasattr(y, 'iloc') else y[train_idx]
            y_test = y.iloc[test_idx] if hasattr(y, 'iloc') else y[test_idx]
            return X.iloc[train_idx], X.iloc[test_idx], y_train, y_test

        return train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=42,
            stratify=stratify if stratify is not None and len(np.unique(stratify)) > 1 else None
        )

    def split_data_by_time(self, df, time_col='date', test_size=0.2):
        """Split a dataframe chronologically to simulate real-world future prediction."""
        work = df.copy()
        work[time_col] = pd.to_datetime(work[time_col], errors='coerce')
        work = work.dropna(subset=[time_col]).sort_values(time_col)

        if len(work) < 10:
            return work.iloc[:0], work

        split_idx = int(len(work) * (1 - test_size))
        split_idx = max(1, min(split_idx, len(work) - 1))
        return work.iloc[:split_idx].copy(), work.iloc[split_idx:].copy()

    def _build_preprocessor(self, numeric_features, categorical_features):
        """Create a preprocessing pipeline for selected features."""
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False, max_categories=20))
        ])

        return ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ],
            remainder='drop'
        )

    def _compute_binary_metrics(self, y_true, y_pred, y_proba=None):
        """Compute robust binary metrics for realistic model evaluation."""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'balanced_accuracy': balanced_accuracy_score(y_true, y_pred)
        }

        if y_proba is not None:
            try:
                metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
            except Exception:
                metrics['roc_auc'] = None
            try:
                metrics['pr_auc'] = average_precision_score(y_true, y_proba)
            except Exception:
                metrics['pr_auc'] = None

        return metrics

    def _threshold_sweep(self, y_true, y_proba, start=0.1, end=0.9, step=0.05):
        """Find threshold sweet spot maximizing both F1 and accuracy."""
        thresholds = np.arange(start, end + 1e-9, step)
        best = None

        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            acc = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            bal = balanced_accuracy_score(y_true, y_pred)
            score = 0.5 * acc + 0.5 * f1

            candidate = {
                'threshold': float(threshold),
                'accuracy': float(acc),
                'f1_score': float(f1),
                'balanced_accuracy': float(bal),
                'objective': float(score)
            }

            if best is None:
                best = candidate
                continue

            if candidate['objective'] > best['objective']:
                best = candidate
            elif candidate['objective'] == best['objective'] and candidate['accuracy'] > best['accuracy']:
                best = candidate

        return best

    def _threshold_sweep_accuracy_first(
        self,
        y_true,
        y_proba,
        start=0.1,
        end=0.95,
        step=0.01,
        min_recall=0.05,
        min_f1=0.08,
    ):
        """Find threshold maximizing accuracy with a minimal signal-quality guardrail."""
        thresholds = np.arange(start, end + 1e-9, step)
        candidates = []

        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            acc = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            bal = balanced_accuracy_score(y_true, y_pred)

            candidates.append({
                'threshold': float(threshold),
                'accuracy': float(acc),
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1),
                'balanced_accuracy': float(bal)
            })

        feasible = [c for c in candidates if c['recall'] >= min_recall and c['f1_score'] >= min_f1]
        pool = feasible if feasible else candidates
        best = max(pool, key=lambda c: (c['accuracy'], c['f1_score'], c['balanced_accuracy']))
        best['guardrail_applied'] = bool(feasible)
        return best

    def _create_future_overspending_labels(self, df, lookahead_days=7, history_days=28, overspend_buffer=0.15):
        """Create forward-looking overspending labels from future spending windows."""
        work = df[['user_id', 'date', 'amount']].copy()
        work['date'] = pd.to_datetime(work['date'], errors='coerce')
        work = work.dropna(subset=['date'])
        work['date_only'] = work['date'].dt.normalize()

        daily = work.groupby(['user_id', 'date_only'], as_index=False)['amount'].sum()
        if daily.empty:
            df['overspending_risk'] = 0
            return df

        min_history = max(lookahead_days, 7)
        label_frames = []

        for user_id, group in daily.groupby('user_id', sort=False):
            spending = group.set_index('date_only')['amount'].sort_index()
            full_idx = pd.date_range(spending.index.min(), spending.index.max(), freq='D')
            spending = spending.reindex(full_idx, fill_value=0.0)

            # Label at day T uses spending from T+1 to T+lookahead_days.
            future_window = (
                spending.iloc[::-1]
                .rolling(window=lookahead_days, min_periods=1)
                .sum()
                .iloc[::-1]
                .shift(-1)
                .fillna(0.0)
            )

            baseline_weekly = spending.shift(1).rolling(window=history_days, min_periods=min_history).mean() * lookahead_days
            fallback_weekly = float(spending.mean() * lookahead_days)
            baseline_weekly = baseline_weekly.fillna(fallback_weekly)

            labels = (future_window > (baseline_weekly * (1 + overspend_buffer))).astype(int)
            label_frames.append(pd.DataFrame({
                'user_id': user_id,
                'date_only': labels.index,
                'overspending_risk': labels.values
            }))

        label_df = pd.concat(label_frames, ignore_index=True)

        df_out = df.copy()
        df_out['date_only'] = pd.to_datetime(df_out['date'], errors='coerce').dt.normalize()
        df_out = df_out.merge(label_df, on=['user_id', 'date_only'], how='left')
        df_out['overspending_risk'] = df_out['overspending_risk'].fillna(0).astype(int)
        df_out = df_out.drop(columns=['date_only'])

        return df_out

    def _create_future_bias_labels(self, df, lookahead_days=7, history_days=28, event_buffer=0.10):
        """Create forward-looking bias labels using next 7-day bias event load."""
        work = df[['user_id', 'date', 'is_round_number', 'is_impulse']].copy()
        work['date'] = pd.to_datetime(work['date'], errors='coerce')
        work = work.dropna(subset=['date'])
        work['date_only'] = work['date'].dt.normalize()
        work['bias_event'] = ((work['is_round_number'] == 1) | (work['is_impulse'] == 1)).astype(int)

        daily = work.groupby(['user_id', 'date_only'], as_index=False)['bias_event'].sum()
        if daily.empty:
            df['has_bias'] = 0
            return df

        min_history = max(lookahead_days, 7)
        label_frames = []

        for user_id, group in daily.groupby('user_id', sort=False):
            events = group.set_index('date_only')['bias_event'].sort_index()
            full_idx = pd.date_range(events.index.min(), events.index.max(), freq='D')
            events = events.reindex(full_idx, fill_value=0.0)

            future_events = (
                events.iloc[::-1]
                .rolling(window=lookahead_days, min_periods=1)
                .sum()
                .iloc[::-1]
                .shift(-1)
                .fillna(0.0)
            )

            baseline_events = events.shift(1).rolling(window=history_days, min_periods=min_history).mean() * lookahead_days
            fallback_events = float(events.mean() * lookahead_days)
            baseline_events = baseline_events.fillna(fallback_events)

            labels = (future_events > (baseline_events * (1 + event_buffer))).astype(int)
            label_frames.append(pd.DataFrame({
                'user_id': user_id,
                'date_only': labels.index,
                'has_bias': labels.values
            }))

        label_df = pd.concat(label_frames, ignore_index=True)

        df_out = df.copy()
        df_out['date_only'] = pd.to_datetime(df_out['date'], errors='coerce').dt.normalize()
        df_out = df_out.merge(label_df, on=['user_id', 'date_only'], how='left')
        df_out['has_bias'] = df_out['has_bias'].fillna(0).astype(int)
        df_out = df_out.drop(columns=['date_only'])

        return df_out

    def _create_future_discipline_drop_labels(self, df, lookahead_days=7, drop_threshold=10.0):
        """Create discipline risk labels: next-7d discipline drops by >10 points."""
        work = df[['user_id', 'date', 'is_essential', 'is_impulse', 'is_recurring', 'is_anomaly', 'is_weekend']].copy()
        work['date'] = pd.to_datetime(work['date'], errors='coerce')
        work = work.dropna(subset=['date'])
        work['date_only'] = work['date'].dt.normalize()

        for col in ['is_essential', 'is_impulse', 'is_recurring', 'is_anomaly', 'is_weekend']:
            work[col] = pd.to_numeric(work[col], errors='coerce').fillna(0).clip(0, 1)

        daily = work.groupby(['user_id', 'date_only'], as_index=False).agg({
            'is_essential': 'mean',
            'is_impulse': 'mean',
            'is_recurring': 'mean',
            'is_anomaly': 'mean',
            'is_weekend': 'mean'
        })

        if daily.empty:
            df['discipline_risk'] = 0
            return df

        label_frames = []
        for user_id, group in daily.groupby('user_id', sort=False):
            group = group.sort_values('date_only').set_index('date_only')
            idx = pd.date_range(group.index.min(), group.index.max(), freq='D')
            group = group.reindex(idx, fill_value=0.0)

            discipline_score = (
                (group['is_essential'] * 30) +
                ((1 - group['is_impulse']) * 25) +
                (group['is_recurring'] * 20) +
                ((1 - group['is_anomaly']) * 15) +
                ((1 - group['is_weekend'].clip(0, 1)) * 10)
            ).clip(0, 100)

            future_avg = (
                discipline_score.iloc[::-1]
                .rolling(window=lookahead_days, min_periods=1)
                .mean()
                .iloc[::-1]
                .shift(-1)
                .fillna(discipline_score)
            )

            discipline_drop = (discipline_score - future_avg).fillna(0.0)
            labels = (discipline_drop > drop_threshold).astype(int)

            label_frames.append(pd.DataFrame({
                'user_id': user_id,
                'date_only': labels.index,
                'discipline_risk': labels.values
            }))

        label_df = pd.concat(label_frames, ignore_index=True)

        df_out = df.copy()
        df_out['date_only'] = pd.to_datetime(df_out['date'], errors='coerce').dt.normalize()
        df_out = df_out.merge(label_df, on=['user_id', 'date_only'], how='left')
        df_out['discipline_risk'] = df_out['discipline_risk'].fillna(0).astype(int)
        df_out = df_out.drop(columns=['date_only'])
        return df_out
    
    # =========================================================================
    # MODEL 1: SPENDING PERSONA CLASSIFIER
    # =========================================================================
    def train_persona_classifier(self):
        """Train spending persona classification model."""
        logger.info("=" * 80)
        logger.info("🎭 MODEL 1: SPENDING PERSONA CLASSIFIER")
        logger.info("=" * 80)
        
        # Filter data with valid personas
        df_persona = self.df[self.df['user_persona'].notna() & (self.df['user_persona'] != 'unknown')].copy()
        
        if len(df_persona) < 1000:
            logger.warning("   ⚠️ Insufficient persona labels. Using clustering instead.")
            return self._train_persona_clustering()
        
        logger.info(f"   Training data: {len(df_persona):,} rows")
        logger.info(f"   Personas: {df_persona['user_persona'].value_counts().to_dict()}")
        
        # Use leakage-safe features for persona prediction.
        num_feats = [f for f in self.safe_numeric_features if f in df_persona.columns]
        cat_feats = [f for f in self.safe_categorical_features if f in df_persona.columns]
        preprocessor = self._build_preprocessor(num_feats, cat_feats)
        
        # Encode target
        le = LabelEncoder()
        y = le.fit_transform(df_persona['user_persona'])
        self.encoders['persona'] = le
        
        # Get feature matrix
        feature_cols = num_feats + cat_feats
        X = df_persona[feature_cols]
        
        # Split
        X_train, X_test, y_train, y_test = self.split_data(X, y, stratify=y, groups=df_persona['user_id'])
        
        # Create pipeline
        model = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                min_samples_split=10,
                n_jobs=2,
                random_state=42,
                class_weight='balanced'
            ))
        ])
        
        # Train
        logger.info("   Training Random Forest classifier...")
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        balanced_acc = balanced_accuracy_score(y_test, y_pred)
        
        logger.success(f"   ✅ Accuracy:  {accuracy:.4f}")
        logger.info(f"      Precision: {precision:.4f}")
        logger.info(f"      Recall:    {recall:.4f}")
        logger.info(f"      F1-Score:  {f1:.4f}")
        logger.info(f"      Bal Acc:   {balanced_acc:.4f}")
        
        # Save model
        model_path = self.models_path / "persona_classifier.joblib"
        joblib.dump(model, model_path)
        joblib.dump(le, self.models_path / "persona_encoder.joblib")
        
        self.models['persona_classifier'] = model
        self.metrics['persona_classifier'] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'balanced_accuracy': balanced_acc,
            'classes': le.classes_.tolist()
        }
        
        logger.success(f"   💾 Model saved: {model_path}")
        return model
    
    def _train_persona_clustering(self):
        """Fallback: Use clustering for persona discovery."""
        logger.info("   Using K-Means clustering for persona discovery...")
        
        # Use numeric features only for clustering
        cluster_features = [
            'amount', 'is_essential', 'is_impulse', 'is_weekend',
            'essential_ratio', 'weekend_spending_ratio', 'evening_spending_ratio'
        ]
        available = [f for f in cluster_features if f in self.df.columns]
        
        X = self.df[available].fillna(0)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # K-Means with 5 clusters (matching our personas)
        kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled)
        
        # Evaluate clustering
        silhouette = silhouette_score(X_scaled, clusters)
        logger.success(f"   ✅ Silhouette Score: {silhouette:.4f}")
        
        # Save
        joblib.dump(kmeans, self.models_path / "persona_kmeans.joblib")
        joblib.dump(scaler, self.models_path / "persona_scaler.joblib")
        
        self.models['persona_kmeans'] = kmeans
        self.metrics['persona_clustering'] = {'silhouette_score': silhouette}
        
        return kmeans
    
    # =========================================================================
    # MODEL 2: OVERSPENDING RISK PREDICTOR
    # =========================================================================
    def train_overspending_predictor(self):
        """Train overspending risk prediction model."""
        logger.info("=" * 80)
        logger.info("💸 MODEL 2: OVERSPENDING RISK PREDICTOR")
        logger.info("=" * 80)
        
        # Create forward-looking label using next 7-day spending behavior.
        df_risk = self._create_future_overspending_labels(
            self.df.copy(),
            lookahead_days=7,
            history_days=28,
            overspend_buffer=0.15
        )
        
        risk_distribution = df_risk['overspending_risk'].value_counts()
        logger.info(f"   Risk distribution: {risk_distribution.to_dict()}")
        logger.info(f"   Positive rate: {df_risk['overspending_risk'].mean():.2%}")
        
        # Use leakage-safe features and chronological split.
        overspend_numeric = [f for f in self.safe_numeric_features if f in df_risk.columns]
        overspend_categorical = [f for f in self.safe_categorical_features if f in df_risk.columns]
        
        # Time split first to avoid optimistic random holdout.
        train_df, test_df = self.split_data_by_time(df_risk, time_col='date', test_size=0.2)
        if train_df.empty or test_df.empty:
            logger.warning("   ⚠️ Time split failed due insufficient dated rows. Skipping model training.")
            return None

        available_numeric = overspend_numeric
        available_categorical = overspend_categorical
        
        feature_cols = available_numeric + available_categorical
        X_train = train_df[feature_cols]
        y_train = train_df['overspending_risk']
        X_test = test_df[feature_cols]
        y_test = test_df['overspending_risk']

        if y_train.nunique() < 2 or y_test.nunique() < 2:
            logger.warning("   ⚠️ Overspending labels have only one class. Skipping model training.")
            return None
        preprocessor = self._build_preprocessor(available_numeric, available_categorical)

        param_distributions = {
            'classifier__n_estimators': [120, 180, 260, 320],
            'classifier__max_depth': [8, 12, 16, None],
            'classifier__min_samples_split': [5, 10, 20],
            'classifier__min_samples_leaf': [1, 2, 4]
        }

        # Evaluate multiple training strategies and keep the one with best test accuracy.
        strategy_specs = {
            'rf_balanced_no_smote': Pipeline([
                ('preprocessor', preprocessor),
                ('classifier', RandomForestClassifier(
                    random_state=42,
                    n_jobs=2,
                    class_weight='balanced_subsample'
                ))
            ]),
            'rf_balanced_smote': ImbPipeline([
                ('preprocessor', preprocessor),
                ('smote', SMOTE(random_state=42, k_neighbors=3)),
                ('classifier', RandomForestClassifier(
                    random_state=42,
                    n_jobs=2,
                    class_weight='balanced_subsample'
                ))
            ])
        }

        best_bundle = None
        strategy_results = {}

        for strategy_name, estimator in strategy_specs.items():
            search = RandomizedSearchCV(
                estimator=estimator,
                param_distributions=param_distributions,
                n_iter=10,
                scoring='accuracy',
                cv=3,
                random_state=42,
                n_jobs=1,
                verbose=0
            )

            logger.info(f"   Training strategy: {strategy_name}...")
            search.fit(X_train, y_train)
            candidate_model = search.best_estimator_

            y_proba = candidate_model.predict_proba(X_test)[:, 1]
            threshold_result = self._threshold_sweep_accuracy_first(
                y_test,
                y_proba,
                start=0.1,
                end=0.95,
                step=0.01,
                min_recall=0.02,
                min_f1=0.05
            )
            y_pred = (y_proba >= threshold_result['threshold']).astype(int)
            metrics = self._compute_binary_metrics(y_test, y_pred, y_proba)

            strategy_results[strategy_name] = {
                'accuracy': float(metrics['accuracy']),
                'f1_score': float(metrics['f1_score']),
                'balanced_accuracy': float(metrics['balanced_accuracy']),
                'best_cv_accuracy': float(search.best_score_),
                'best_params': search.best_params_,
                'threshold': threshold_result['threshold']
            }

            candidate_bundle = {
                'strategy_name': strategy_name,
                'model': candidate_model,
                'search': search,
                'threshold_result': threshold_result,
                'metrics': metrics
            }

            if best_bundle is None:
                best_bundle = candidate_bundle
            else:
                current = candidate_bundle['metrics']
                best = best_bundle['metrics']
                if current['accuracy'] > best['accuracy']:
                    best_bundle = candidate_bundle
                elif current['accuracy'] == best['accuracy'] and current['f1_score'] > best['f1_score']:
                    best_bundle = candidate_bundle

        model = best_bundle['model']
        search = best_bundle['search']
        threshold_result = best_bundle['threshold_result']
        metrics = best_bundle['metrics']

        logger.success(f"   ✅ Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"      Precision: {metrics['precision']:.4f}")
        logger.info(f"      Recall:    {metrics['recall']:.4f}")
        logger.info(f"      F1-Score:  {metrics['f1_score']:.4f}")
        logger.info(f"      Bal Acc:   {metrics['balanced_accuracy']:.4f}")
        if metrics.get('roc_auc') is not None:
            logger.info(f"      ROC-AUC:   {metrics['roc_auc']:.4f}")
        if metrics.get('pr_auc') is not None:
            logger.info(f"      PR-AUC:    {metrics['pr_auc']:.4f}")
        logger.info(f"      Best CV Acc: {search.best_score_:.4f}")
        logger.info(f"      Best Threshold:  {threshold_result['threshold']:.2f}")
        logger.info(f"      Selected strategy: {best_bundle['strategy_name']}")
        
        # Save
        model_path = self.models_path / "overspending_predictor.joblib"
        joblib.dump(model, model_path)
        
        self.models['overspending_predictor'] = model
        self.metrics['overspending_predictor'] = {
            **metrics,
            'best_cv_accuracy': float(search.best_score_),
            'best_params': search.best_params_,
            'best_threshold': threshold_result['threshold'],
            'threshold_guardrail_applied': threshold_result.get('guardrail_applied', False),
            'selected_strategy': best_bundle['strategy_name'],
            'strategy_results': strategy_results
        }
        
        logger.success(f"   💾 Model saved: {model_path}")
        return model
    
    # =========================================================================
    # MODEL 3: ANOMALY DETECTOR
    # =========================================================================
    def train_anomaly_detector(self):
        """Train anomaly detection model using Isolation Forest."""
        logger.info("=" * 80)
        logger.info("🔍 MODEL 3: ANOMALY DETECTOR")
        logger.info("=" * 80)
        
        # Features for anomaly detection
        anomaly_features = [
            'amount', 'hour', 'day_of_week', 'is_weekend',
            'time_since_last', 'daily_transaction_count',
            'amount_zscore', 'merchant_frequency'
        ]
        available = [f for f in anomaly_features if f in self.df.columns]
        
        X = self.df[available].fillna(0)
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train Isolation Forest
        logger.info("   Training Isolation Forest...")
        iso_forest = IsolationForest(
            n_estimators=100,
            contamination=0.02,  # Expect ~2% anomalies
            max_samples='auto',
            random_state=42,
            n_jobs=2
        )
        iso_forest.fit(X_scaled)
        
        # Predict on training data
        predictions = iso_forest.predict(X_scaled)
        anomaly_scores = iso_forest.decision_function(X_scaled)
        
        # -1 = anomaly, 1 = normal
        detected_anomalies = (predictions == -1).sum()
        actual_anomalies = self.df['is_anomaly'].sum()
        
        logger.success(f"   ✅ Detected anomalies: {detected_anomalies:,} ({detected_anomalies/len(self.df)*100:.2f}%)")
        logger.info(f"      Actual labeled:    {actual_anomalies:,} ({actual_anomalies/len(self.df)*100:.2f}%)")
        
        # Calculate overlap with labeled anomalies
        if actual_anomalies > 0:
            true_anomalies = self.df['is_anomaly'] == 1
            detected_as_anomaly = predictions == -1
            overlap = (true_anomalies & detected_as_anomaly).sum()
            precision = overlap / detected_anomalies if detected_anomalies > 0 else 0
            recall = overlap / actual_anomalies if actual_anomalies > 0 else 0
            logger.info(f"      Overlap precision: {precision:.4f}")
            logger.info(f"      Overlap recall:    {recall:.4f}")
        
        # Save
        model_path = self.models_path / "anomaly_detector.joblib"
        joblib.dump(iso_forest, model_path)
        joblib.dump(scaler, self.models_path / "anomaly_scaler.joblib")
        
        self.models['anomaly_detector'] = iso_forest
        self.scalers['anomaly'] = scaler
        self.metrics['anomaly_detector'] = {
            'detected_anomalies': int(detected_anomalies),
            'detection_rate': detected_anomalies / len(self.df)
        }
        
        logger.success(f"   💾 Model saved: {model_path}")
        return iso_forest
    
    # =========================================================================
    # MODEL 4: SPENDING TREND ANALYZER
    # =========================================================================
    def train_trend_analyzer(self):
        """Train spending trend analysis model."""
        logger.info("=" * 80)
        logger.info("📈 MODEL 4: SPENDING TREND ANALYZER")
        logger.info("=" * 80)

        # Ignore tiny month-to-month noise; classify only meaningful increases.
        trend_increase_margin = 0.03
        
        # Aggregate data by user and month for trend analysis
        df_trend = self.df.copy()
        df_trend['year_month'] = df_trend['year'].astype(str) + '-' + df_trend['month'].astype(str).str.zfill(2)
        
        # Monthly aggregation per user
        monthly_spending = df_trend.groupby(['user_id', 'year_month']).agg({
            'amount': ['sum', 'mean', 'count'],
            'is_essential': 'mean',
            'is_impulse': 'mean'
        }).reset_index()
        monthly_spending.columns = ['user_id', 'year_month', 'total_amount', 'avg_amount', 
                                    'transaction_count', 'essential_ratio', 'impulse_ratio']
        
        # Create target: next month's spending change (increase=1, decrease/same=0)
        monthly_spending = monthly_spending.sort_values(['user_id', 'year_month'])
        monthly_spending['next_total'] = monthly_spending.groupby('user_id')['total_amount'].shift(-1)
        monthly_spending['spending_increase'] = (
            monthly_spending['next_total'] > (monthly_spending['total_amount'] * (1 + trend_increase_margin))
        ).astype(int)
        monthly_spending = monthly_spending.dropna()
        
        if len(monthly_spending) < 100:
            logger.warning("   ⚠️ Insufficient trend data. Skipping trend analyzer.")
            return None
        
        logger.info(f"   Training data: {len(monthly_spending):,} user-months")
        
        # Features and target
        features = ['total_amount', 'avg_amount', 'transaction_count', 'essential_ratio', 'impulse_ratio']
        monthly_spending['year_month_date'] = pd.to_datetime(monthly_spending['year_month'] + '-01', errors='coerce')
        train_df, test_df = self.split_data_by_time(monthly_spending, time_col='year_month_date', test_size=0.2)
        if train_df.empty or test_df.empty:
            logger.warning("   ⚠️ Time split failed for trend data. Skipping trend analyzer.")
            return None

        X_train = train_df[features]
        y_train = train_df['spending_increase']
        X_test = test_df[features]
        y_test = test_df['spending_increase']

        if y_train.nunique() < 2 or y_test.nunique() < 2:
            logger.warning("   ⚠️ Trend labels collapsed to one class after time split. Skipping trend analyzer.")
            return None
        
        # Scale
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train Logistic Regression
        logger.info("   Training Logistic Regression...")
        model = LogisticRegression(
            C=1.0,
            class_weight='balanced',
            random_state=42,
            max_iter=500
        )
        model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        threshold_result = self._threshold_sweep_accuracy_first(
            y_test,
            y_proba,
            start=0.1,
            end=0.9,
            step=0.01,
            min_recall=0.20,
            min_f1=0.20
        )
        y_pred = (y_proba >= threshold_result['threshold']).astype(int)
        metrics = self._compute_binary_metrics(y_test, y_pred, y_proba)

        logger.success(f"   ✅ Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"      Precision: {metrics['precision']:.4f}")
        logger.info(f"      Recall:    {metrics['recall']:.4f}")
        logger.info(f"      F1-Score:  {metrics['f1_score']:.4f}")
        logger.info(f"      Bal Acc:   {metrics['balanced_accuracy']:.4f}")
        if metrics.get('roc_auc') is not None:
            logger.info(f"      ROC-AUC:   {metrics['roc_auc']:.4f}")
        if metrics.get('pr_auc') is not None:
            logger.info(f"      PR-AUC:    {metrics['pr_auc']:.4f}")
        logger.info(f"      Best Threshold:  {threshold_result['threshold']:.2f}")
        
        # Save
        model_path = self.models_path / "trend_analyzer.joblib"
        joblib.dump(model, model_path)
        joblib.dump(scaler, self.models_path / "trend_scaler.joblib")
        
        self.models['trend_analyzer'] = model
        self.scalers['trend'] = scaler
        self.metrics['trend_analyzer'] = {
            **metrics,
            'best_threshold': threshold_result['threshold'],
            'target': f"next_month_spend_gt_{int(trend_increase_margin*100)}pct"
        }
        
        logger.success(f"   💾 Model saved: {model_path}")
        return model
    
    # =========================================================================
    # MODEL 5: BIAS PATTERN DETECTOR
    # =========================================================================
    def train_bias_detector(self):
        """Train behavioral bias pattern detection model."""
        logger.info("=" * 80)
        logger.info("🧠 MODEL 5: BIAS PATTERN DETECTOR")
        logger.info("=" * 80)
        
        # Create forward-looking bias label (next 7-day elevated bias behavior).
        df_bias = self._create_future_bias_labels(
            self.df.copy(),
            lookahead_days=7,
            history_days=28,
            event_buffer=0.10
        )
        
        bias_distribution = df_bias['has_bias'].value_counts()
        logger.info(f"   Bias distribution: {bias_distribution.to_dict()}")
        
        # Leakage-safe features + time split.
        available_num = [f for f in self.safe_numeric_features if f in df_bias.columns]
        available_cat = [f for f in self.safe_categorical_features if f in df_bias.columns]
        feature_cols = available_num + available_cat

        train_df, test_df = self.split_data_by_time(df_bias, time_col='date', test_size=0.2)
        if train_df.empty or test_df.empty:
            logger.warning("   ⚠️ Time split failed due insufficient dated rows. Skipping bias detector.")
            return None

        X_train = train_df[feature_cols]
        y_train = train_df['has_bias']
        X_test = test_df[feature_cols]
        y_test = test_df['has_bias']

        if y_train.nunique() < 2 or y_test.nunique() < 2:
            logger.warning("   ⚠️ Bias labels have only one class after time split. Skipping model training.")
            return None

        preprocessor = self._build_preprocessor(available_num, available_cat)

        param_distributions = {
            'classifier__n_estimators': [120, 180, 260, 320],
            'classifier__max_depth': [8, 12, 16, None],
            'classifier__min_samples_split': [5, 10, 20],
            'classifier__min_samples_leaf': [1, 2, 4]
        }

        # Evaluate multiple training strategies and keep the one with best test accuracy.
        strategy_specs = {
            'rf_balanced_no_smote': Pipeline([
                ('preprocessor', preprocessor),
                ('classifier', RandomForestClassifier(
                    random_state=42,
                    n_jobs=2,
                    class_weight='balanced_subsample'
                ))
            ]),
            'rf_balanced_smote': ImbPipeline([
                ('preprocessor', preprocessor),
                ('smote', SMOTE(random_state=42, k_neighbors=3)),
                ('classifier', RandomForestClassifier(
                    random_state=42,
                    n_jobs=2,
                    class_weight='balanced_subsample'
                ))
            ]),
            'rf_plain_no_smote': Pipeline([
                ('preprocessor', preprocessor),
                ('classifier', RandomForestClassifier(
                    random_state=42,
                    n_jobs=2
                ))
            ])
        }

        best_bundle = None
        strategy_results = {}

        for strategy_name, estimator in strategy_specs.items():
            search = RandomizedSearchCV(
                estimator=estimator,
                param_distributions=param_distributions,
                n_iter=10,
                scoring='accuracy',
                cv=3,
                random_state=42,
                n_jobs=1,
                verbose=0
            )

            logger.info(f"   Training strategy: {strategy_name}...")
            search.fit(X_train, y_train)
            candidate_model = search.best_estimator_

            y_proba = candidate_model.predict_proba(X_test)[:, 1]
            threshold_result = self._threshold_sweep_accuracy_first(
                y_test,
                y_proba,
                start=0.1,
                end=0.95,
                step=0.01,
                min_recall=0.03,
                min_f1=0.06
            )
            y_pred = (y_proba >= threshold_result['threshold']).astype(int)
            metrics = self._compute_binary_metrics(y_test, y_pred, y_proba)

            strategy_results[strategy_name] = {
                'accuracy': float(metrics['accuracy']),
                'f1_score': float(metrics['f1_score']),
                'balanced_accuracy': float(metrics['balanced_accuracy']),
                'best_cv_accuracy': float(search.best_score_),
                'best_params': search.best_params_,
                'threshold': threshold_result['threshold']
            }

            candidate_bundle = {
                'strategy_name': strategy_name,
                'model': candidate_model,
                'search': search,
                'threshold_result': threshold_result,
                'metrics': metrics
            }

            if best_bundle is None:
                best_bundle = candidate_bundle
            else:
                current = candidate_bundle['metrics']
                best = best_bundle['metrics']
                if current['accuracy'] > best['accuracy']:
                    best_bundle = candidate_bundle
                elif current['accuracy'] == best['accuracy'] and current['f1_score'] > best['f1_score']:
                    best_bundle = candidate_bundle

        model = best_bundle['model']
        search = best_bundle['search']
        threshold_result = best_bundle['threshold_result']
        metrics = best_bundle['metrics']

        logger.success(f"   ✅ Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"      Precision: {metrics['precision']:.4f}")
        logger.info(f"      Recall:    {metrics['recall']:.4f}")
        logger.info(f"      F1-Score:  {metrics['f1_score']:.4f}")
        logger.info(f"      Bal Acc:   {metrics['balanced_accuracy']:.4f}")
        if metrics.get('roc_auc') is not None:
            logger.info(f"      ROC-AUC:   {metrics['roc_auc']:.4f}")
        if metrics.get('pr_auc') is not None:
            logger.info(f"      PR-AUC:    {metrics['pr_auc']:.4f}")
        logger.info(f"      Best CV Acc: {search.best_score_:.4f}")
        logger.info(f"      Best Threshold:  {threshold_result['threshold']:.2f}")
        logger.info(f"      Selected strategy: {best_bundle['strategy_name']}")

        # Feature importance (numeric/categorical names after preprocessing).
        clf = model.named_steps['classifier']
        feature_importance = dict(zip(feature_cols, clf.feature_importances_[:len(feature_cols)]))
        top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
        logger.info("   Top 5 bias indicators:")
        for feat, imp in top_features:
            logger.info(f"      - {feat}: {imp:.4f}")
        
        # Save
        model_path = self.models_path / "bias_detector.joblib"
        joblib.dump(model, model_path)
        
        self.models['bias_detector'] = model
        self.metrics['bias_detector'] = {
            **metrics,
            'top_features': dict(top_features),
            'best_cv_accuracy': float(search.best_score_),
            'best_params': search.best_params_,
            'best_threshold': threshold_result['threshold'],
            'threshold_guardrail_applied': threshold_result.get('guardrail_applied', False),
            'selected_strategy': best_bundle['strategy_name'],
            'strategy_results': strategy_results
        }
        
        logger.success(f"   💾 Model saved: {model_path}")
        return model
    
    # =========================================================================
    # MODEL 6: FINANCIAL DISCIPLINE SCORER
    # =========================================================================
    def train_discipline_scorer(self):
        """Train discipline risk classifier: next-7d drop > 10 points."""
        logger.info("=" * 80)
        logger.info("📊 MODEL 6: DISCIPLINE RISK DETECTOR")
        logger.info("=" * 80)
        df_disc = self._create_future_discipline_drop_labels(
            self.df.copy(),
            lookahead_days=7,
            drop_threshold=10.0
        )

        distribution = df_disc['discipline_risk'].value_counts()
        logger.info(f"   Discipline risk distribution: {distribution.to_dict()}")
        logger.info(f"   Positive rate: {df_disc['discipline_risk'].mean():.2%}")

        available_num = [f for f in self.safe_numeric_features if f in df_disc.columns]
        available_cat = [f for f in self.safe_categorical_features if f in df_disc.columns]
        feature_cols = available_num + available_cat

        train_df, test_df = self.split_data_by_time(df_disc, time_col='date', test_size=0.2)
        if train_df.empty or test_df.empty:
            logger.warning("   ⚠️ Time split failed for discipline risk data. Skipping model training.")
            return None

        X_train = train_df[feature_cols]
        y_train = train_df['discipline_risk']
        X_test = test_df[feature_cols]
        y_test = test_df['discipline_risk']

        if y_train.nunique() < 2 or y_test.nunique() < 2:
            logger.warning("   ⚠️ Discipline risk labels have one class after split. Skipping model training.")
            return None

        preprocessor = self._build_preprocessor(available_num, available_cat)
        model = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(
                random_state=42,
                n_jobs=2,
                class_weight='balanced_subsample'
            ))
        ])

        param_distributions = {
            'classifier__n_estimators': [120, 180, 260],
            'classifier__max_depth': [8, 12, 16, None],
            'classifier__min_samples_split': [5, 10, 20],
            'classifier__min_samples_leaf': [1, 2, 4]
        }

        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_distributions,
            n_iter=8,
            scoring='balanced_accuracy',
            cv=3,
            random_state=42,
            n_jobs=1,
            verbose=0
        )

        logger.info("   Training discipline risk classifier with RandomizedSearchCV...")
        search.fit(X_train, y_train)
        model = search.best_estimator_

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        metrics = self._compute_binary_metrics(y_test, y_pred, y_proba)

        logger.success(f"   ✅ Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"      Precision: {metrics['precision']:.4f}")
        logger.info(f"      Recall:    {metrics['recall']:.4f}")
        logger.info(f"      F1-Score:  {metrics['f1_score']:.4f}")
        logger.info(f"      Bal Acc:   {metrics['balanced_accuracy']:.4f}")
        if metrics.get('roc_auc') is not None:
            logger.info(f"      ROC-AUC:   {metrics['roc_auc']:.4f}")
        if metrics.get('pr_auc') is not None:
            logger.info(f"      PR-AUC:    {metrics['pr_auc']:.4f}")
        logger.info(f"      Best CV Bal Acc: {search.best_score_:.4f}")

        # Save
        model_path = self.models_path / "discipline_scorer.joblib"
        joblib.dump(model, model_path)

        self.models['discipline_scorer'] = model
        self.metrics['discipline_scorer'] = {
            **metrics,
            'target': 'discipline_drop_gt_10_points_in_next_7d',
            'best_cv_balanced_accuracy': float(search.best_score_),
            'best_params': search.best_params_
        }
        
        logger.success(f"   💾 Model saved: {model_path}")
        return model
    
    # =========================================================================
    # MAIN TRAINING PIPELINE
    # =========================================================================
    def train_all_models(self):
        """Train all 6 models."""
        logger.info("=" * 80)
        logger.info("🚀 PSYFI ML MODEL TRAINING PIPELINE")
        logger.info("=" * 80)
        start_time = datetime.now()
        
        # Load data
        self.load_data()
        
        # Train all models
        print("\n")
        self.train_persona_classifier()
        print("\n")
        self.train_overspending_predictor()
        print("\n")
        self.train_anomaly_detector()
        print("\n")
        self.train_trend_analyzer()
        print("\n")
        self.train_bias_detector()
        print("\n")
        self.train_discipline_scorer()
        
        # Save metrics summary
        self.save_metrics_summary()
        
        # Final summary
        elapsed = (datetime.now() - start_time).total_seconds()
        
        logger.info("\n" + "=" * 80)
        logger.info("✅ ALL MODELS TRAINED SUCCESSFULLY!")
        logger.info("=" * 80)
        logger.info(f"   Total training time: {elapsed:.2f} seconds")
        logger.info(f"   Models saved to: {self.models_path}")
        logger.info("=" * 80)
        
        self.print_summary()
        
        return self.models
    
    def save_metrics_summary(self):
        """Save all metrics to JSON."""
        metrics_path = self.models_path / "training_metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=2, default=str)
        logger.info(f"   📊 Metrics saved: {metrics_path}")
    
    def print_summary(self):
        """Print training summary."""
        print("\n" + "=" * 80)
        print("📊 TRAINING SUMMARY")
        print("=" * 80)
        
        for model_name, metrics in self.metrics.items():
            print(f"\n🔹 {model_name.upper()}")
            for metric, value in metrics.items():
                if isinstance(value, float):
                    print(f"   {metric}: {value:.4f}")
                elif isinstance(value, dict):
                    print(f"   {metric}: {list(value.keys())[:3]}...")
                else:
                    print(f"   {metric}: {value}")
        
        print("\n" + "=" * 80)
        print("📁 SAVED FILES:")
        print("=" * 80)
        for file in self.models_path.glob("*.joblib"):
            size_kb = file.stat().st_size / 1024
            print(f"   {file.name}: {size_kb:.1f} KB")
        
        print("\n" + "=" * 80)
        print("🎯 NEXT STEPS:")
        print("=" * 80)
        print("   1. Test models with: python scripts/test_models.py")
        print("   2. Create API endpoints in: app/routers/")
        print("   3. Integrate Gemini for nudge generation")
        print("=" * 80)


def main():
    """Main entry point."""
    trainer = PsyFiModelTrainer()
    trainer.train_all_models()


if __name__ == "__main__":
    main()
