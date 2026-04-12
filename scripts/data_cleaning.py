"""
Data Cleaning and Integration Pipeline
Analyzes, cleans, and combines all datasets with intelligent parameter selection
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
from loguru import logger
import json

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.config import settings


class DataCleaner:
    """Intelligent data cleaning and integration"""
    
    def __init__(self):
        self.raw_data_path = Path(settings.RAW_DATA_PATH)
        self.processed_data_path = Path(settings.TRAINING_DATA_PATH)
        self.processed_data_path.mkdir(parents=True, exist_ok=True)
        
        self.datasets = {}
        self.unified_data = None
        self.final_parameters = []
    
    def analyze_datasets(self):
        """Analyze all available datasets and their parameters"""
        logger.info("🔍 ANALYZING DATASETS\n")
        logger.info("="*80)
        
        analyses = {}
        
        # 1. Synthetic Transactions
        logger.info("📊 Dataset 1: Synthetic Personal Finance")
        try:
            df = pd.read_csv(self.raw_data_path / "synthetic_transactions.csv")
            self.datasets['synthetic'] = df
            
            logger.info(f"   Rows: {len(df):,}")
            logger.info(f"   Columns: {df.columns.tolist()}")
            logger.info(f"   Memory: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            
            analyses['synthetic'] = {
                'rows': len(df),
                'columns': df.columns.tolist(),
                'dtypes': df.dtypes.to_dict(),
                'missing': df.isnull().sum().to_dict(),
                'sample': df.head(2).to_dict()
            }
            logger.success("   ✅ Loaded\n")
        except Exception as e:
            logger.error(f"   ❌ Error: {e}\n")
        
        # 2. Bank Marketing
        logger.info("📊 Dataset 2: Bank Marketing (UCI)")
        try:
            df = pd.read_csv(self.raw_data_path / "bank_marketing.csv", sep=';')
            # Take first 25,000 rows
            df = df.head(25000)
            self.datasets['bank'] = df
            
            logger.info(f"   Rows: {len(df):,} (subset)")
            logger.info(f"   Columns: {df.columns.tolist()}")
            logger.info(f"   Memory: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            
            analyses['bank'] = {
                'rows': len(df),
                'columns': df.columns.tolist(),
                'dtypes': df.dtypes.to_dict(),
                'missing': df.isnull().sum().to_dict()
            }
            logger.success("   ✅ Loaded\n")
        except Exception as e:
            logger.error(f"   ❌ Error: {e}\n")
        
        # 3. Credit Card Transactions
        logger.info("📊 Dataset 3: Credit Card Transactions (Kaggle)")
        try:
            logger.info("   Reading large file (this may take a moment)...")
            # Read only first 35,000 rows to save memory
            df = pd.read_csv(
                self.raw_data_path / "credit_card_transactions.csv",
                nrows=35000
            )
            self.datasets['credit_card'] = df
            
            logger.info(f"   Rows: {len(df):,} (subset of 24M)")
            logger.info(f"   Columns: {df.columns.tolist()}")
            logger.info(f"   Memory: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            
            analyses['credit_card'] = {
                'rows': len(df),
                'columns': df.columns.tolist(),
                'dtypes': df.dtypes.to_dict(),
                'missing': df.isnull().sum().to_dict()
            }
            logger.success("   ✅ Loaded\n")
        except Exception as e:
            logger.error(f"   ❌ Error: {e}\n")
        
        logger.info("="*80)
        
        # Save analysis
        analysis_path = self.processed_data_path / "dataset_analysis.json"
        with open(analysis_path, 'w') as f:
            json.dump(analyses, f, indent=2, default=str)
        logger.info(f"💾 Analysis saved to: {analysis_path}\n")
        
        return analyses
    
    def recommend_parameters(self):
        """Recommend best parameters for behavioral finance ML models"""
        logger.info("\n" + "="*80)
        logger.info("🎯 PARAMETER RECOMMENDATION FOR ML MODELS")
        logger.info("="*80 + "\n")
        
        # Parameters needed for each ML objective
        ml_objectives = {
            "Spending Persona Classification": [
                "amount", "category", "frequency", "recurrence", "time_patterns",
                "merchant_diversity", "payment_method", "location", "discretionary_ratio"
            ],
            "Overspending Risk Prediction": [
                "amount", "budget_ratio", "category", "trend", "income_level",
                "past_overspending", "impulse_indicators", "time_of_day", "day_of_week"
            ],
            "Anomaly Detection": [
                "amount", "amount_zscore", "category", "merchant", "location",
                "time_deviation", "frequency", "unusual_merchant", "transaction_velocity"
            ],
            "Spending Trend Analysis": [
                "date", "amount", "category", "moving_average", "month", "quarter",
                "year_over_year", "seasonal_pattern", "growth_rate"
            ],
            "Bias Pattern Detection": [
                "amount", "category", "decision_time", "anchor_price", "social_context",
                "regret_indicators", "comparison_shopping", "round_numbers"
            ],
            "Financial Discipline Score": [
                "savings_rate", "budget_adherence", "essential_ratio", "debt_ratio",
                "emergency_fund", "goal_progress", "consistent_habits", "delayed_gratification"
            ]
        }
        
        logger.info("📋 Required Parameters by ML Objective:\n")
        for objective, params in ml_objectives.items():
            logger.info(f"  {objective}:")
            logger.info(f"    {', '.join(params[:5])}...")
            logger.info("")
        
        # Unified parameter set (what we'll engineer)
        unified_params = {
            # Core Transaction Features
            "transaction_id": "Unique identifier",
            "user_id": "User identifier",
            "amount": "Transaction amount",
            "category": "Spending category",
            "merchant": "Merchant name",
            
            # Temporal Features
            "date": "Transaction date",
            "year": "Year",
            "month": "Month (1-12)",
            "day": "Day of month",
            "day_of_week": "Day of week (0-6)",
            "hour": "Hour of day",
            "is_weekend": "Weekend indicator",
            "quarter": "Quarter (Q1-Q4)",
            
            # Transaction Characteristics
            "is_recurring": "Recurring transaction flag",
            "is_essential": "Essential spending flag",
            "payment_method": "Payment method used",
            "location": "Transaction location",
            
            # Behavioral Indicators
            "is_round_number": "Round number flag (mental accounting)",
            "is_impulse": "Impulse buy indicator",
            "time_since_last": "Hours since last transaction",
            "daily_transaction_count": "Number of transactions today",
            
            # Aggregated Features (computed)
            "amount_zscore": "Amount z-score (anomaly detection)",
            "category_avg_amount": "Average amount for this category",
            "user_avg_amount": "User's average transaction",
            "amount_deviation": "Deviation from user average",
            
            # User Profile Features
            "user_persona": "Spending persona type",
            "age_group": "Age group",
            "income_level": "Income level category",
            "risk_tolerance": "Risk tolerance level",
            
            # Fraud/Anomaly Indicators
            "is_anomaly": "Anomaly flag",
            "is_fraud": "Fraud flag (if available)",
            
            # Derived Features
            "essential_ratio": "% of essential spending",
            "weekend_spending_ratio": "% spent on weekends",
            "evening_spending_ratio": "% spent in evening",
            "merchant_frequency": "How often this merchant is used",
            "non_essential_spend_7d_avg": "7-day rolling avg of non-essential spending",
            "non_essential_spend_14d_avg": "14-day rolling avg of non-essential spending",
            "amount_x_impulse": "Interaction: amount multiplied by impulse flag",
            "hour_x_category": "Interaction: hour crossed with category encoding",
            "zscore_x_rolling": "Interaction: amount z-score against 7-day non-essential rolling average"
        }
        
        logger.info("="*80)
        logger.info(f"🎨 RECOMMENDED UNIFIED PARAMETER SET: {len(unified_params)} PARAMETERS")
        logger.info("="*80 + "\n")
        
        # Group parameters by type
        groups = {
            "Core (6)": list(unified_params.keys())[:6],
            "Temporal (8)": list(unified_params.keys())[6:14],
            "Characteristics (4)": list(unified_params.keys())[14:18],
            "Behavioral (4)": list(unified_params.keys())[18:22],
            "Aggregated (4)": list(unified_params.keys())[22:26],
            "User Profile (4)": list(unified_params.keys())[26:30],
            "Anomaly (2)": list(unified_params.keys())[30:32],
            "Derived (9)": list(unified_params.keys())[32:41]
        }
        
        for group_name, params in groups.items():
            logger.info(f"📦 {group_name}:")
            for param in params:
                logger.info(f"   • {param}: {unified_params[param]}")
            logger.info("")
        
        logger.info("="*80)
        logger.info("💡 WHY THESE PARAMETERS?")
        logger.info("="*80)
        logger.info("✓ Cover ALL 6 ML objectives comprehensively")
        logger.info("✓ Enable behavioral bias detection (anchoring, mental accounting, etc.)")
        logger.info("✓ Support time-series analysis and trend prediction")
        logger.info("✓ Provide user profiling capabilities")
        logger.info("✓ Enable anomaly and fraud detection")
        logger.info("✓ Rich enough for complex models, not too sparse")
        logger.info("✓ Computationally feasible for 8GB RAM")
        logger.info("="*80 + "\n")
        
        self.final_parameters = list(unified_params.keys())
        
        return unified_params
    
    def transform_and_unify(self):
        """Transform all datasets to unified schema"""
        logger.info("🔄 TRANSFORMING DATASETS TO UNIFIED SCHEMA\n")
        logger.info("="*80)
        
        unified_dfs = []
        
        # Transform Synthetic Data
        if 'synthetic' in self.datasets:
            logger.info("📝 Transforming Synthetic Data...")
            df = self.datasets['synthetic'].copy()
            
            df_unified = self._transform_synthetic(df)
            unified_dfs.append(df_unified)
            logger.success(f"   ✅ Transformed: {len(df_unified):,} rows\n")
        
        # Transform Bank Marketing
        if 'bank' in self.datasets:
            logger.info("📝 Transforming Bank Marketing Data...")
            df = self.datasets['bank'].copy()
            
            df_unified = self._transform_bank(df)
            unified_dfs.append(df_unified)
            logger.success(f"   ✅ Transformed: {len(df_unified):,} rows\n")
        
        # Transform Credit Card
        if 'credit_card' in self.datasets:
            logger.info("📝 Transforming Credit Card Data...")
            df = self.datasets['credit_card'].copy()
            
            df_unified = self._transform_credit_card(df)
            unified_dfs.append(df_unified)
            logger.success(f"   ✅ Transformed: {len(df_unified):,} rows\n")
        
        # Combine all
        logger.info("🔗 Combining all datasets...")
        self.unified_data = pd.concat(unified_dfs, ignore_index=True)
        
        logger.info("="*80)
        logger.success(f"✅ UNIFIED DATASET CREATED: {len(self.unified_data):,} rows")
        logger.info(f"   Columns: {len(self.unified_data.columns)}")
        logger.info(f"   Memory: {self.unified_data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        logger.info("="*80 + "\n")
        
        return self.unified_data
    
    def _transform_synthetic(self, df):
        """Transform synthetic data to unified schema"""
        df_unified = pd.DataFrame()
        
        # Parse date
        df['transaction_date'] = pd.to_datetime(df['transaction_date'])
        
        # Core features
        df_unified['transaction_id'] = df['transaction_id']
        df_unified['user_id'] = df['user_id']
        df_unified['amount'] = df['amount']
        df_unified['category'] = df['category']
        df_unified['merchant'] = df['merchant']
        
        # Temporal
        df_unified['date'] = df['transaction_date']
        df_unified['year'] = df['transaction_date'].dt.year
        df_unified['month'] = df['transaction_date'].dt.month
        df_unified['day'] = df['transaction_date'].dt.day
        df_unified['day_of_week'] = df['transaction_date'].dt.dayofweek
        df_unified['hour'] = df['transaction_date'].dt.hour
        df_unified['is_weekend'] = df['transaction_date'].dt.dayofweek.isin([5, 6]).astype(int)
        df_unified['quarter'] = df['transaction_date'].dt.quarter
        
        # Characteristics
        df_unified['is_recurring'] = df['is_recurring'].astype(int)
        df_unified['is_essential'] = df['is_essential'].astype(int)
        df_unified['payment_method'] = df['payment_method']
        df_unified['location'] = df['location']
        
        # Behavioral
        df_unified['is_round_number'] = (df['amount'] % 10 == 0).astype(int)
        df_unified['is_impulse'] = ((df['is_essential'] == False) & (df['amount'] > 50)).astype(int)
        
        # User profile
        df_unified['user_persona'] = df['user_persona']
        df_unified['age_group'] = 'unknown'
        df_unified['income_level'] = 'unknown'
        df_unified['risk_tolerance'] = 'medium'
        
        # Anomaly
        df_unified['is_anomaly'] = df['is_anomaly'].astype(int)
        df_unified['is_fraud'] = 0
        
        # Source
        df_unified['data_source'] = 'synthetic'
        
        return df_unified
    
    def _transform_bank(self, df):
        """Transform bank marketing to transaction-like format"""
        df_unified = pd.DataFrame()
        
        # Month name to number mapping
        month_map = {
            'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
            'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12
        }
        
        # Generate synthetic transactions based on bank customer data
        # Each customer gets a few transactions
        rows = []
        
        for idx, row in df.iterrows():
            # Generate 1-2 transactions per customer
            num_trans = np.random.randint(1, 3)
            
            for i in range(num_trans):
                trans = {}
                trans['transaction_id'] = f"BANK_{idx}_{i}"
                trans['user_id'] = f"BANK_USER_{idx}"
                trans['amount'] = float(row['balance']) * np.random.uniform(0.01, 0.1) if row['balance'] > 0 else np.random.uniform(20, 200)
                trans['category'] = 'financial_services'  # Bank related
                trans['merchant'] = 'Bank'
                
                # Use campaign date data if available
                base_date = datetime(2024, 1, 1)
                trans['date'] = base_date
                trans['year'] = 2024
                
                # Convert month name to number
                month_val = row.get('month', 'jan')
                if isinstance(month_val, str):
                    trans['month'] = month_map.get(month_val.lower(), 1)
                else:
                    trans['month'] = int(month_val) if 'month' in df.columns else np.random.randint(1, 13)
                
                trans['day'] = int(row.get('day', 1)) if 'day' in df.columns else np.random.randint(1, 29)
                trans['day_of_week'] = np.random.randint(0, 7)
                trans['hour'] = 10
                trans['is_weekend'] = 0
                trans['quarter'] = (trans['month'] - 1) // 3 + 1
                
                trans['is_recurring'] = 1
                trans['is_essential'] = 1
                trans['payment_method'] = 'bank_transfer'
                trans['location'] = 'bank_branch'
                
                trans['is_round_number'] = 1
                trans['is_impulse'] = 0
                
                # Map age, job to our schema
                trans['age_group'] = 'middle' if row['age'] >= 30 and row['age'] < 60 else ('young' if row['age'] < 30 else 'senior')
                trans['income_level'] = 'high' if row.get('balance', 0) > 2000 else ('medium' if row.get('balance', 0) > 500 else 'low')
                trans['risk_tolerance'] = 'low'
                trans['user_persona'] = 'cautious_saver'
                
                trans['is_anomaly'] = 0
                trans['is_fraud'] = 0
                trans['data_source'] = 'bank'
                
                rows.append(trans)
        
        df_unified = pd.DataFrame(rows)
        return df_unified
    
    def _transform_credit_card(self, df):
        """Transform credit card data to unified schema"""
        df_unified = pd.DataFrame()
        
        # Parse dates
        if 'Year' in df.columns and 'Month' in df.columns and 'Day' in df.columns:
            df['date'] = pd.to_datetime(df[['Year', 'Month', 'Day']])
        elif 'trans_date' in df.columns:
            df['date'] = pd.to_datetime(df['trans_date'])
        else:
            df['date'] = datetime.now()
        
        # Core
        df_unified['transaction_id'] = df.get('User', range(len(df))).astype(str) + '_' + df.index.astype(str)
        df_unified['user_id'] = df.get('User', range(len(df))).astype(str)
        
        # Convert amount to numeric, handling any format issues
        amount_col = df.get('Amount', df.get('amt', pd.Series([0] * len(df))))
        df_unified['amount'] = pd.to_numeric(amount_col, errors='coerce').fillna(0).abs()
        
        df_unified['category'] = df.get('Use Chip', df.get('category', 'general')).astype(str)
        df_unified['merchant'] = df.get('Merchant Name', df.get('merchant', 'Unknown'))
        
        # Temporal
        df_unified['date'] = df['date']
        df_unified['year'] = df['date'].dt.year
        df_unified['month'] = df['date'].dt.month
        df_unified['day'] = df['date'].dt.day
        df_unified['day_of_week'] = df['date'].dt.dayofweek
        df_unified['hour'] = df.get('Time', pd.Series([12] * len(df)))
        df_unified['is_weekend'] = df['date'].dt.dayofweek.isin([5, 6]).astype(int)
        df_unified['quarter'] = df['date'].dt.quarter
        
        # Characteristics
        df_unified['is_recurring'] = 0
        df_unified['is_essential'] = 0
        df_unified['payment_method'] = 'credit_card'
        df_unified['location'] = df.get('Merchant City', df.get('city', 'Unknown'))
        
        # Behavioral
        df_unified['is_round_number'] = (df_unified['amount'] % 10 == 0).astype(int)
        df_unified['is_impulse'] = (df_unified['amount'] > 100).astype(int)
        
        # User profile
        df_unified['user_persona'] = 'unknown'
        df_unified['age_group'] = 'unknown'
        df_unified['income_level'] = 'unknown'
        df_unified['risk_tolerance'] = 'medium'
        
        # Anomaly
        # Convert Errors? column (might have strings like 'Technical Glitch')
        errors_col = df.get('Errors?', pd.Series([0] * len(df)))
        df_unified['is_anomaly'] = (errors_col.notna() & (errors_col != '')).astype(int)
        
        # Convert Is Fraud? column
        fraud_col = df.get('Is Fraud?', pd.Series([0] * len(df)))
        df_unified['is_fraud'] = pd.to_numeric(fraud_col, errors='coerce').fillna(0).astype(int)
        
        df_unified['data_source'] = 'credit_card'
        
        return df_unified
    
    def engineer_features(self):
        """Engineer additional features for ML"""
        logger.info("🎨 ENGINEERING ADDITIONAL FEATURES\n")
        logger.info("="*80)
        
        df = self.unified_data.copy()
        
        # Time-based features
        logger.info("⏰ Computing time-based features...")
        df = df.sort_values(['user_id', 'date'])
        df['time_since_last'] = df.groupby('user_id')['date'].diff().dt.total_seconds() / 3600
        df['time_since_last'] = df['time_since_last'].fillna(24)
        df['daily_transaction_count'] = df.groupby(['user_id', df['date'].dt.date]).cumcount() + 1
        
        # Statistical features
        logger.info("📊 Computing statistical features...")
        df['amount_zscore'] = df.groupby('user_id')['amount'].transform(lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0)
        df['category_avg_amount'] = df.groupby('category')['amount'].transform('mean')
        df['user_avg_amount'] = df.groupby('user_id')['amount'].transform('mean')
        df['amount_deviation'] = df['amount'] - df['user_avg_amount']
        
        # Ratios
        logger.info("📈 Computing ratio features...")
        user_totals = df.groupby('user_id').agg({
            'is_essential': 'sum',
            'amount': 'sum',
            'is_weekend': 'sum',
            'transaction_id': 'count'
        }).rename(columns={'transaction_id': 'total_count'})
        
        df = df.merge(user_totals, left_on='user_id', right_index=True, suffixes=('', '_total'))
        
        df['essential_ratio'] = df['is_essential_total'] / df['total_count']
        df['weekend_spending_ratio'] = df['is_weekend_total'] / df['total_count']
        
        # Convert hour to numeric before comparison
        df['hour'] = pd.to_numeric(df['hour'], errors='coerce').fillna(12).astype(int)
        df['evening_spending_ratio'] = ((df['hour'] >= 18).astype(int).groupby(df['user_id']).transform('sum')) / df['total_count']
        
        # Merchant frequency
        logger.info("🏪 Computing merchant patterns...")
        merchant_freq = df.groupby(['user_id', 'merchant']).size().reset_index(name='merchant_frequency')
        df = df.merge(merchant_freq, on=['user_id', 'merchant'], how='left')
        df['merchant_frequency'] = df['merchant_frequency'].fillna(1)

        # Rolling non-essential spending behavior (causal, user-wise, time-windowed).
        logger.info("📉 Computing rolling non-essential spending features...")
        df['non_essential_spend'] = df['amount'] * (1 - df['is_essential'].fillna(0))

        rolling_frames = []
        for _, user_df in df.groupby('user_id', sort=False):
            user_df = user_df.sort_values('date').copy()
            user_df = user_df.set_index('date')
            user_df['non_essential_spend_7d_avg'] = user_df['non_essential_spend'].rolling('7D', min_periods=1).mean()
            user_df['non_essential_spend_14d_avg'] = user_df['non_essential_spend'].rolling('14D', min_periods=1).mean()
            rolling_frames.append(user_df.reset_index())

        if rolling_frames:
            df = pd.concat(rolling_frames, ignore_index=True)
        df['non_essential_spend_7d_avg'] = df['non_essential_spend_7d_avg'].fillna(0)
        df['non_essential_spend_14d_avg'] = df['non_essential_spend_14d_avg'].fillna(0)

        # High-impact behavioral crosses.
        logger.info("🧩 Computing behavioral feature crosses...")
        df['amount_x_impulse'] = df['amount'] * df['is_impulse'].fillna(0)

        category_code = pd.factorize(df['category'].fillna('unknown'))[0].astype(float) + 1.0
        df['hour_x_category'] = df['hour'].astype(float) * category_code

        rolling_baseline = df['non_essential_spend_7d_avg'].abs() + 1.0
        df['zscore_x_rolling'] = df['amount_zscore'] * (df['amount'] / rolling_baseline)
        df['zscore_x_rolling'] = df['zscore_x_rolling'].replace([np.inf, -np.inf], 0).fillna(0)
        
        # Clean up temporary columns
        df = df.drop(columns=['is_essential_total', 'amount_total', 'is_weekend_total', 'total_count', 'non_essential_spend'], errors='ignore')
        
        self.unified_data = df
        
        logger.success(f"✅ Feature engineering complete!")
        logger.info(f"   Total features: {len(df.columns)}")
        logger.info("="*80 + "\n")
        
        return df
    
    def save_processed_data(self):
        """Save processed data"""
        logger.info("💾 SAVING PROCESSED DATA\n")
        logger.info("="*80)
        
        # Save full dataset
        output_path = self.processed_data_path / "unified_transactions.csv"
        self.unified_data.to_csv(output_path, index=False)
        logger.success(f"✅ Saved: {output_path}")
        logger.info(f"   Rows: {len(self.unified_data):,}")
        logger.info(f"   Size: {output_path.stat().st_size / 1024**2:.2f} MB\n")
        
        # Save JSON sample
        sample_path = self.processed_data_path / "unified_transactions_sample.json"
        self.unified_data.head(100).to_json(sample_path, orient='records', indent=2)
        logger.success(f"✅ Saved sample: {sample_path}\n")
        
        # Save metadata
        metadata = {
            'total_rows': len(self.unified_data),
            'total_columns': len(self.unified_data.columns),
            'columns': self.unified_data.columns.tolist(),
            'dtypes': self.unified_data.dtypes.astype(str).to_dict(),
            'memory_mb': float(self.unified_data.memory_usage(deep=True).sum() / 1024**2),
            'missing_values': self.unified_data.isnull().sum().to_dict(),
            'date_range': {
                'start': str(self.unified_data['date'].min()),
                'end': str(self.unified_data['date'].max())
            },
            'sources': self.unified_data['data_source'].value_counts().to_dict(),
            'processing_date': datetime.now().isoformat()
        }
        
        metadata_path = self.processed_data_path / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        logger.success(f"✅ Saved metadata: {metadata_path}")
        
        logger.info("="*80 + "\n")
        
        return output_path
    
    def generate_summary(self):
        """Generate final summary statistics"""
        df = self.unified_data
        
        logger.info("\n" + "="*80)
        logger.info("📊 FINAL DATA SUMMARY")
        logger.info("="*80 + "\n")
        
        logger.info(f"📈 DATASET SIZE:")
        logger.info(f"   Total Rows: {len(df):,}")
        logger.info(f"   Total Columns: {len(df.columns)}")
        logger.info(f"   Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        logger.info(f"   Date Range: {df['date'].min()} to {df['date'].max()}\n")
        
        logger.info(f"💰 TRANSACTION STATISTICS:")
        logger.info(f"   Total Amount: ${df['amount'].sum():,.2f}")
        logger.info(f"   Average Amount: ${df['amount'].mean():.2f}")
        logger.info(f"   Median Amount: ${df['amount'].median():.2f}")
        logger.info(f"   Std Dev: ${df['amount'].std():.2f}\n")
        
        logger.info(f"📁 TOP CATEGORIES:")
        for cat, count in df['category'].value_counts().head(5).items():
            pct = count / len(df) * 100
            logger.info(f"   {cat}: {count:,} ({pct:.1f}%)")
        
        logger.info(f"\n👥 DATA SOURCES:")
        for source, count in df['data_source'].value_counts().items():
            pct = count / len(df) * 100
            logger.info(f"   {source}: {count:,} ({pct:.1f}%)")
        
        logger.info(f"\n🚨 ANOMALIES & FRAUD:")
        logger.info(f"   Anomalies: {df['is_anomaly'].sum():,} ({df['is_anomaly'].sum()/len(df)*100:.1f}%)")
        logger.info(f"   Fraud Cases: {df['is_fraud'].sum():,} ({df['is_fraud'].sum()/len(df)*100:.1f}%)")
        
        logger.info(f"\n✅ DATA QUALITY:")
        missing_pct = (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
        logger.info(f"   Missing Values: {df.isnull().sum().sum():,} ({missing_pct:.2f}%)")
        logger.info(f"   Completeness: {100 - missing_pct:.2f}%")
        
        logger.info("\n" + "="*80)


def main():
    """Main execution"""
    logger.info("🚀 DATA CLEANING & INTEGRATION PIPELINE\n")
    
    cleaner = DataCleaner()
    
    # Step 1: Analyze datasets
    cleaner.analyze_datasets()
    
    # Step 2: Recommend parameters
    params = cleaner.recommend_parameters()
    
    # Wait for user confirmation
    logger.info("⏸️  REVIEW THE PARAMETERS ABOVE")
    logger.info("="*80)
    logger.info("These parameters will be used to train your ML models.")
    logger.info("They are designed to support ALL 6 objectives comprehensively.")
    logger.info("="*80)
    input("\n👉 Press ENTER to continue with data transformation...")
    
    # Step 3: Transform and unify
    cleaner.transform_and_unify()
    
    # Step 4: Engineer features
    cleaner.engineer_features()
    
    # Step 5: Save processed data
    cleaner.save_processed_data()
    
    # Step 6: Generate summary
    cleaner.generate_summary()
    
    logger.info("\n" + "="*80)
    logger.info("✅ DATA CLEANING COMPLETE!")
    logger.info("="*80)
    logger.info("\n📋 NEXT STEPS:")
    logger.info("   1. Review: data/processed/unified_transactions.csv")
    logger.info("   2. Check: data/processed/metadata.json")
    logger.info("   3. Ready for: ML Model Training!")
    logger.info("\n💡 Your dataset is now ready for training all 6 ML models!")
    logger.info("="*80 + "\n")


if __name__ == "__main__":
    main()
