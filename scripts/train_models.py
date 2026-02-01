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
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Models
from sklearn.ensemble import (
    RandomForestClassifier, 
    GradientBoostingClassifier,
    IsolationForest,
    RandomForestRegressor
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.cluster import KMeans
from sklearn.svm import SVC

# Metrics
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score,
    silhouette_score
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
            'merchant_frequency'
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
    
    def split_data(self, X, y, test_size=0.2, stratify=None):
        """Split data into train and test sets."""
        return train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=42,
            stratify=stratify if stratify is not None and len(np.unique(stratify)) > 1 else None
        )
    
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
        
        # Prepare features
        target = 'user_persona'
        preprocessor, num_feats, cat_feats = self.prepare_features(target)
        
        # Encode target
        le = LabelEncoder()
        y = le.fit_transform(df_persona[target])
        self.encoders['persona'] = le
        
        # Get feature matrix
        feature_cols = num_feats + cat_feats
        X = df_persona[feature_cols]
        
        # Split
        X_train, X_test, y_train, y_test = self.split_data(X, y, stratify=y)
        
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
        
        logger.success(f"   ✅ Accuracy:  {accuracy:.4f}")
        logger.info(f"      Precision: {precision:.4f}")
        logger.info(f"      Recall:    {recall:.4f}")
        logger.info(f"      F1-Score:  {f1:.4f}")
        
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
        
        # Create overspending risk label based on amount deviation
        # High risk if spending is significantly above user average
        df_risk = self.df.copy()
        df_risk['overspending_risk'] = (df_risk['amount_deviation'] > 1.5).astype(int)
        
        risk_distribution = df_risk['overspending_risk'].value_counts()
        logger.info(f"   Risk distribution: {risk_distribution.to_dict()}")
        
        # Select features (excluding leakage columns)
        overspend_numeric = [
            'amount', 'year', 'month', 'day', 'day_of_week', 'hour',
            'is_weekend', 'quarter', 'is_recurring', 'is_essential',
            'is_round_number', 'is_impulse', 'time_since_last', 
            'daily_transaction_count', 'category_avg_amount', 'user_avg_amount',
            'essential_ratio', 'weekend_spending_ratio', 'evening_spending_ratio',
            'merchant_frequency'
        ]
        overspend_categorical = ['category', 'payment_method', 'location', 'age_group', 'income_level']
        
        # Filter available features
        available_numeric = [f for f in overspend_numeric if f in df_risk.columns]
        available_categorical = [f for f in overspend_categorical if f in df_risk.columns]
        
        feature_cols = available_numeric + available_categorical
        X = df_risk[feature_cols]
        y = df_risk['overspending_risk']
        
        # Split
        X_train, X_test, y_train, y_test = self.split_data(X, y, stratify=y)
        
        # Create preprocessor for these specific features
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
        
        # Create pipeline with Gradient Boosting
        model = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', GradientBoostingClassifier(
                n_estimators=100,
                max_depth=8,
                learning_rate=0.1,
                min_samples_split=10,
                random_state=42
            ))
        ])
        
        # Train
        logger.info("   Training Gradient Boosting classifier...")
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        logger.success(f"   ✅ Accuracy:  {accuracy:.4f}")
        logger.info(f"      Precision: {precision:.4f}")
        logger.info(f"      Recall:    {recall:.4f}")
        logger.info(f"      F1-Score:  {f1:.4f}")
        
        # Save
        model_path = self.models_path / "overspending_predictor.joblib"
        joblib.dump(model, model_path)
        
        self.models['overspending_predictor'] = model
        self.metrics['overspending_predictor'] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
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
        monthly_spending['spending_increase'] = (monthly_spending['next_total'] > monthly_spending['total_amount']).astype(int)
        monthly_spending = monthly_spending.dropna()
        
        if len(monthly_spending) < 100:
            logger.warning("   ⚠️ Insufficient trend data. Skipping trend analyzer.")
            return None
        
        logger.info(f"   Training data: {len(monthly_spending):,} user-months")
        
        # Features and target
        features = ['total_amount', 'avg_amount', 'transaction_count', 'essential_ratio', 'impulse_ratio']
        X = monthly_spending[features]
        y = monthly_spending['spending_increase']
        
        # Split
        X_train, X_test, y_train, y_test = self.split_data(X, y)
        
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
        y_pred = model.predict(X_test_scaled)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        logger.success(f"   ✅ Accuracy:  {accuracy:.4f}")
        logger.info(f"      Precision: {precision:.4f}")
        logger.info(f"      Recall:    {recall:.4f}")
        logger.info(f"      F1-Score:  {f1:.4f}")
        
        # Save
        model_path = self.models_path / "trend_analyzer.joblib"
        joblib.dump(model, model_path)
        joblib.dump(scaler, self.models_path / "trend_scaler.joblib")
        
        self.models['trend_analyzer'] = model
        self.scalers['trend'] = scaler
        self.metrics['trend_analyzer'] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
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
        
        # Create bias labels based on behavioral indicators
        df_bias = self.df.copy()
        
        # Identify potential biases
        # 1. Mental Accounting: Round numbers suggest mental accounting
        # 2. Present Bias: Impulse purchases
        # 3. Loss Aversion: Preference for cheaper options (below average)
        # 4. Anchoring: Transactions close to category average
        # 5. Herd Behavior: Following popular merchants
        
        # Multi-label bias detection (simplified to binary for each)
        df_bias['has_bias'] = (
            (df_bias['is_round_number'] == 1) |  # Mental accounting
            (df_bias['is_impulse'] == 1) |        # Present bias
            (df_bias['amount_deviation'] > 2)      # Potential anchoring/confirmation bias
        ).astype(int)
        
        bias_distribution = df_bias['has_bias'].value_counts()
        logger.info(f"   Bias distribution: {bias_distribution.to_dict()}")
        
        # Features for bias detection
        bias_features = [
            'amount', 'is_round_number', 'is_impulse', 'hour', 'is_weekend',
            'essential_ratio', 'evening_spending_ratio', 'merchant_frequency',
            'amount_deviation', 'time_since_last'
        ]
        available = [f for f in bias_features if f in df_bias.columns]
        
        X = df_bias[available].fillna(0)
        y = df_bias['has_bias']
        
        # Split
        X_train, X_test, y_train, y_test = self.split_data(X, y, stratify=y)
        
        # Scale
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train Random Forest
        logger.info("   Training Random Forest classifier...")
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_split=10,
            n_jobs=2,
            random_state=42,
            class_weight='balanced'
        )
        model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test_scaled)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        logger.success(f"   ✅ Accuracy:  {accuracy:.4f}")
        logger.info(f"      Precision: {precision:.4f}")
        logger.info(f"      Recall:    {recall:.4f}")
        logger.info(f"      F1-Score:  {f1:.4f}")
        
        # Feature importance
        feature_importance = dict(zip(available, model.feature_importances_))
        top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
        logger.info("   Top 5 bias indicators:")
        for feat, imp in top_features:
            logger.info(f"      - {feat}: {imp:.4f}")
        
        # Save
        model_path = self.models_path / "bias_detector.joblib"
        joblib.dump(model, model_path)
        joblib.dump(scaler, self.models_path / "bias_scaler.joblib")
        
        self.models['bias_detector'] = model
        self.scalers['bias'] = scaler
        self.metrics['bias_detector'] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'top_features': dict(top_features)
        }
        
        logger.success(f"   💾 Model saved: {model_path}")
        return model
    
    # =========================================================================
    # MODEL 6: FINANCIAL DISCIPLINE SCORER
    # =========================================================================
    def train_discipline_scorer(self):
        """Train financial discipline scoring model."""
        logger.info("=" * 80)
        logger.info("📊 MODEL 6: FINANCIAL DISCIPLINE SCORER")
        logger.info("=" * 80)
        
        # Aggregate user-level features for discipline scoring
        user_metrics = self.df.groupby('user_id').agg({
            'amount': ['mean', 'std', 'sum'],
            'is_essential': 'mean',
            'is_impulse': 'mean',
            'is_recurring': 'mean',
            'is_anomaly': 'mean',
            'essential_ratio': 'mean',
            'weekend_spending_ratio': 'mean',
            'evening_spending_ratio': 'mean',
            'transaction_id': 'count'
        }).reset_index()
        
        user_metrics.columns = [
            'user_id', 'avg_amount', 'std_amount', 'total_spent',
            'essential_pct', 'impulse_pct', 'recurring_pct', 'anomaly_pct',
            'essential_ratio', 'weekend_ratio', 'evening_ratio', 'transaction_count'
        ]
        
        # Create discipline score (0-100)
        # Higher score = better discipline
        user_metrics['discipline_score'] = (
            (user_metrics['essential_pct'] * 30) +           # Essential spending: max 30
            ((1 - user_metrics['impulse_pct']) * 25) +       # Low impulse: max 25
            (user_metrics['recurring_pct'] * 20) +           # Regular payments: max 20
            ((1 - user_metrics['anomaly_pct']) * 15) +       # Low anomalies: max 15
            ((1 - user_metrics['weekend_ratio'].clip(0, 1)) * 10)  # Balanced weekend: max 10
        ).clip(0, 100)
        
        logger.info(f"   Users analyzed: {len(user_metrics):,}")
        logger.info(f"   Discipline score range: {user_metrics['discipline_score'].min():.1f} - {user_metrics['discipline_score'].max():.1f}")
        logger.info(f"   Average discipline: {user_metrics['discipline_score'].mean():.1f}")
        
        # Features for predicting discipline score
        features = ['avg_amount', 'std_amount', 'essential_pct', 'impulse_pct', 
                    'recurring_pct', 'transaction_count']
        X = user_metrics[features].fillna(0)
        y = user_metrics['discipline_score']
        
        # Split
        X_train, X_test, y_train, y_test = self.split_data(X, y)
        
        # Scale
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train Random Forest Regressor
        logger.info("   Training Random Forest Regressor...")
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            n_jobs=2,
            random_state=42
        )
        model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test_scaled)
        
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        logger.success(f"   ✅ MAE:  {mae:.4f}")
        logger.info(f"      RMSE: {rmse:.4f}")
        logger.info(f"      R²:   {r2:.4f}")
        
        # Save
        model_path = self.models_path / "discipline_scorer.joblib"
        joblib.dump(model, model_path)
        joblib.dump(scaler, self.models_path / "discipline_scaler.joblib")
        
        self.models['discipline_scorer'] = model
        self.scalers['discipline'] = scaler
        self.metrics['discipline_scorer'] = {
            'mae': mae,
            'rmse': rmse,
            'r2_score': r2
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
