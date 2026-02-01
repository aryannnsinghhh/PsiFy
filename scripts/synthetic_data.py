"""
Synthetic Data Generator
Generates realistic financial transaction data with behavioral bias patterns
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from faker import Faker
import json
from loguru import logger
import random

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.config import settings

fake = Faker()
np.random.seed(settings.RANDOM_STATE)
random.seed(settings.RANDOM_STATE)


class SyntheticDataGenerator:
    """Generates synthetic financial transaction data"""
    
    def __init__(self, num_rows=20000, num_users=500):
        self.num_rows = num_rows
        self.num_users = num_users
        self.raw_data_path = Path(settings.RAW_DATA_PATH)
        self.raw_data_path.mkdir(parents=True, exist_ok=True)
        
        # Spending categories with typical amounts
        self.categories = {
            'groceries': {'min': 20, 'max': 200, 'essential': True, 'recurring': True},
            'dining': {'min': 15, 'max': 150, 'essential': False, 'recurring': False},
            'transportation': {'min': 10, 'max': 100, 'essential': True, 'recurring': True},
            'utilities': {'min': 50, 'max': 300, 'essential': True, 'recurring': True},
            'entertainment': {'min': 20, 'max': 200, 'essential': False, 'recurring': False},
            'shopping': {'min': 30, 'max': 500, 'essential': False, 'recurring': False},
            'healthcare': {'min': 50, 'max': 400, 'essential': True, 'recurring': False},
            'rent': {'min': 500, 'max': 2000, 'essential': True, 'recurring': True},
            'subscriptions': {'min': 10, 'max': 50, 'essential': False, 'recurring': True},
            'travel': {'min': 100, 'max': 1000, 'essential': False, 'recurring': False}
        }
        
        self.merchants = {
            'groceries': ['Walmart', 'Target', 'Whole Foods', 'Kroger', 'Trader Joes'],
            'dining': ['McDonalds', 'Starbucks', 'Chipotle', 'Local Restaurant', 'Pizza Hut'],
            'transportation': ['Uber', 'Lyft', 'Gas Station', 'Public Transit', 'Parking'],
            'utilities': ['Electric Co', 'Water Utility', 'Internet Provider', 'Gas Company'],
            'entertainment': ['Netflix', 'Cinema', 'Spotify', 'Gaming Store', 'Concert Venue'],
            'shopping': ['Amazon', 'Best Buy', 'Clothing Store', 'Online Retailer', 'Mall'],
            'healthcare': ['Pharmacy', 'Doctor Office', 'Hospital', 'Dentist', 'Insurance'],
            'rent': ['Property Manager', 'Landlord', 'Rent Payment'],
            'subscriptions': ['Netflix', 'Spotify', 'Gym', 'Software Service', 'Magazine'],
            'travel': ['Airline', 'Hotel', 'Travel Agency', 'Car Rental', 'Airbnb']
        }
        
        self.payment_methods = ['credit_card', 'debit_card', 'cash', 'digital_wallet', 'bank_transfer']
        
        # User personas with bias patterns
        self.personas = {
            'impulsive_spender': {
                'weight': 0.2,
                'bias_patterns': ['present_bias', 'loss_aversion'],
                'spending_multiplier': 1.5
            },
            'cautious_saver': {
                'weight': 0.25,
                'bias_patterns': ['loss_aversion', 'status_quo_bias'],
                'spending_multiplier': 0.7
            },
            'balanced': {
                'weight': 0.3,
                'bias_patterns': ['mental_accounting'],
                'spending_multiplier': 1.0
            },
            'social_spender': {
                'weight': 0.15,
                'bias_patterns': ['herd_mentality', 'confirmation_bias'],
                'spending_multiplier': 1.3
            },
            'budget_conscious': {
                'weight': 0.1,
                'bias_patterns': ['anchoring_bias', 'mental_accounting'],
                'spending_multiplier': 0.8
            }
        }
    
    def generate_users(self):
        """Generate user profiles"""
        users = []
        
        for user_id in range(1, self.num_users + 1):
            # Assign persona based on weights
            persona = np.random.choice(
                list(self.personas.keys()),
                p=[p['weight'] for p in self.personas.values()]
            )
            
            user = {
                'user_id': user_id,
                'username': fake.user_name(),
                'age': np.random.randint(18, 70),
                'income_level': np.random.choice(['low', 'medium', 'high'], p=[0.3, 0.5, 0.2]),
                'persona': persona,
                'risk_tolerance': np.random.choice(['low', 'medium', 'high']),
                'bias_patterns': self.personas[persona]['bias_patterns'],
                'spending_multiplier': self.personas[persona]['spending_multiplier']
            }
            users.append(user)
        
        return users
    
    def generate_transactions(self, users):
        """Generate transactions with bias patterns"""
        transactions = []
        start_date = datetime.now() - timedelta(days=365)
        
        transactions_per_user = self.num_rows // len(users)
        
        for user in users:
            user_transactions = 0
            
            while user_transactions < transactions_per_user:
                # Select category
                category = np.random.choice(list(self.categories.keys()))
                cat_info = self.categories[category]
                
                # Base amount with user's spending multiplier
                base_amount = np.random.uniform(cat_info['min'], cat_info['max'])
                amount = base_amount * user['spending_multiplier']
                
                # Add bias-specific patterns
                amount = self._apply_bias_patterns(amount, user, category)
                
                # Generate transaction date
                days_ago = np.random.randint(0, 365)
                transaction_date = start_date + timedelta(days=days_ago)
                
                # Merchant
                merchant = np.random.choice(self.merchants[category])
                
                # Payment method
                payment_method = np.random.choice(self.payment_methods)
                
                # Check if anomaly (5% chance)
                is_anomaly = np.random.random() < 0.05
                if is_anomaly:
                    amount *= np.random.uniform(2.0, 4.0)  # Anomalous spending
                
                transaction = {
                    'transaction_id': f"TXN{len(transactions) + 1:06d}",
                    'user_id': user['user_id'],
                    'amount': round(amount, 2),
                    'category': category,
                    'merchant': merchant,
                    'payment_method': payment_method,
                    'transaction_date': transaction_date.strftime('%Y-%m-%d %H:%M:%S'),
                    'is_recurring': cat_info['recurring'],
                    'is_essential': cat_info['essential'],
                    'is_anomaly': is_anomaly,
                    'user_persona': user['persona'],
                    'location': fake.city()
                }
                
                transactions.append(transaction)
                user_transactions += 1
        
        # Shuffle transactions
        random.shuffle(transactions)
        
        return transactions[:self.num_rows]
    
    def _apply_bias_patterns(self, amount, user, category):
        """Apply behavioral bias patterns to transaction amounts"""
        
        # Present Bias - Higher spending on non-essentials
        if 'present_bias' in user['bias_patterns'] and not self.categories[category]['essential']:
            amount *= np.random.uniform(1.2, 1.5)
        
        # Loss Aversion - Smaller transactions more frequent
        if 'loss_aversion' in user['bias_patterns']:
            amount *= np.random.uniform(0.7, 0.9)
        
        # Mental Accounting - Round number spending
        if 'mental_accounting' in user['bias_patterns']:
            amount = round(amount / 10) * 10  # Round to nearest 10
        
        # Anchoring Bias - Spending near typical amounts
        if 'anchoring_bias' in user['bias_patterns']:
            typical_amount = (self.categories[category]['min'] + self.categories[category]['max']) / 2
            amount = typical_amount + np.random.uniform(-20, 20)
        
        # Herd Mentality - Spending in popular categories
        if 'herd_mentality' in user['bias_patterns']:
            if category in ['dining', 'entertainment', 'shopping']:
                amount *= np.random.uniform(1.1, 1.3)
        
        return max(amount, 1.0)  # Ensure positive
    
    def generate_and_save(self):
        """Generate complete dataset and save to CSV and JSON"""
        
        logger.info(f"🎲 Generating synthetic data: {self.num_rows} transactions, {self.num_users} users")
        
        # Generate users
        logger.info("👥 Generating user profiles...")
        users = self.generate_users()
        
        # Generate transactions
        logger.info("💳 Generating transactions with bias patterns...")
        transactions = self.generate_transactions(users)
        
        # Create DataFrames
        df_transactions = pd.DataFrame(transactions)
        df_users = pd.DataFrame(users)
        
        # Save to CSV
        csv_path = self.raw_data_path / "synthetic_transactions.csv"
        df_transactions.to_csv(csv_path, index=False)
        logger.success(f"✅ Saved transactions CSV: {csv_path}")
        logger.info(f"   Rows: {len(df_transactions)}")
        
        # Save to JSON (with sample for inspection)
        json_path = self.raw_data_path / "synthetic_transactions.json"
        df_transactions.to_json(json_path, orient='records', indent=2)
        logger.success(f"✅ Saved transactions JSON: {json_path}")
        
        # Save users
        users_csv_path = self.raw_data_path / "synthetic_users.csv"
        df_users.to_csv(users_csv_path, index=False)
        logger.success(f"✅ Saved users CSV: {users_csv_path}")
        logger.info(f"   Users: {len(df_users)}")
        
        # Generate summary statistics
        self._generate_summary(df_transactions, df_users)
        
        return df_transactions, df_users
    
    def _generate_summary(self, df_transactions, df_users):
        """Generate and display summary statistics"""
        
        logger.info("\n" + "="*80)
        logger.info("📊 SYNTHETIC DATA SUMMARY")
        logger.info("="*80)
        
        logger.info(f"\n💳 TRANSACTIONS:")
        logger.info(f"   Total: {len(df_transactions):,}")
        logger.info(f"   Date Range: {df_transactions['transaction_date'].min()} to {df_transactions['transaction_date'].max()}")
        logger.info(f"   Total Amount: ${df_transactions['amount'].sum():,.2f}")
        logger.info(f"   Avg Amount: ${df_transactions['amount'].mean():.2f}")
        logger.info(f"   Anomalies: {df_transactions['is_anomaly'].sum()} ({df_transactions['is_anomaly'].sum()/len(df_transactions)*100:.1f}%)")
        
        logger.info(f"\n📁 CATEGORIES:")
        for cat, count in df_transactions['category'].value_counts().head().items():
            logger.info(f"   {cat}: {count} ({count/len(df_transactions)*100:.1f}%)")
        
        logger.info(f"\n👥 USER PERSONAS:")
        for persona, count in df_users['persona'].value_counts().items():
            logger.info(f"   {persona}: {count} ({count/len(df_users)*100:.1f}%)")
        
        logger.info(f"\n🧠 BEHAVIORAL BIASES EMBEDDED:")
        logger.info(f"   ✓ Present Bias (impulsive spending)")
        logger.info(f"   ✓ Loss Aversion (smaller transactions)")
        logger.info(f"   ✓ Mental Accounting (round numbers)")
        logger.info(f"   ✓ Anchoring Bias (typical amounts)")
        logger.info(f"   ✓ Herd Mentality (social categories)")
        
        logger.info("\n" + "="*80)


def main():
    """Main execution"""
    logger.info("🚀 Starting Synthetic Data Generation\n")
    
    # Generate 20,000 transactions
    generator = SyntheticDataGenerator(num_rows=20000, num_users=500)
    df_transactions, df_users = generator.generate_and_save()
    
    logger.info("\n" + "="*80)
    logger.info("✅ SYNTHETIC DATA GENERATION COMPLETE!")
    logger.info("="*80)
    logger.info("\n📋 FILES CREATED:")
    logger.info(f"   • data/raw/synthetic_transactions.csv (20,000 rows)")
    logger.info(f"   • data/raw/synthetic_transactions.json")
    logger.info(f"   • data/raw/synthetic_users.csv (500 users)")
    logger.info("\n💡 NEXT: These files are ready for data cleaning!")
    logger.info("="*80)


if __name__ == "__main__":
    main()
