"""
Automated Dataset Downloader
Downloads financial datasets automatically from various sources
"""

import sys
from pathlib import Path
import requests
import zipfile
import io
from loguru import logger
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.config import settings


class DatasetDownloader:
    """Automatically downloads datasets from public sources"""
    
    def __init__(self):
        self.raw_data_path = Path(settings.RAW_DATA_PATH)
        self.raw_data_path.mkdir(parents=True, exist_ok=True)
    
    def download_uci_bank_marketing(self):
        """Download Bank Marketing dataset from UCI"""
        logger.info("📥 Downloading Bank Marketing dataset from UCI...")
        
        try:
            # Direct download URL
            url = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
            
            logger.info(f"   Downloading from: {url}")
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            
            # Extract zip in memory
            logger.info("   Extracting files...")
            with zipfile.ZipFile(io.BytesIO(response.content)) as zip_file:
                # List files in zip
                file_list = zip_file.namelist()
                logger.info(f"   Found nested zips: {file_list}")
                
                # Extract nested zip files
                for filename in file_list:
                    if filename.endswith('.zip'):
                        logger.info(f"   Extracting nested: {filename}")
                        nested_zip_content = zip_file.read(filename)
                        
                        with zipfile.ZipFile(io.BytesIO(nested_zip_content)) as nested_zip:
                            nested_files = nested_zip.namelist()
                            logger.info(f"   Inside {filename}: {nested_files}")
                            
                            # Find CSV file
                            for csv_file in nested_files:
                                if csv_file.endswith('.csv') and ('full' in csv_file.lower() or 'bank' in csv_file.lower()):
                                    content = nested_zip.read(csv_file)
                                    output_path = self.raw_data_path / "bank_marketing.csv"
                                    
                                    with open(output_path, 'wb') as f:
                                        f.write(content)
                                    
                                    # Verify file
                                    df = pd.read_csv(output_path, sep=';', nrows=5)
                                    total_rows = pd.read_csv(output_path, sep=';').shape[0]
                                    
                                    logger.success(f"✅ Bank Marketing dataset downloaded!")
                                    logger.info(f"   Location: {output_path}")
                                    logger.info(f"   Total rows: {total_rows:,}")
                                    logger.info(f"   Columns: {list(df.columns)[:5]}...")
                                    
                                    return True
                
                logger.error("❌ Could not find bank CSV file in nested archives")
                return False
                    
        except Exception as e:
            logger.error(f"❌ Error downloading Bank Marketing dataset: {e}")
            logger.info("   You can manually download from: https://archive.ics.uci.edu/dataset/222/bank+marketing")
            return False
    
    def download_alternative_transaction_data(self):
        """Download alternative public transaction dataset"""
        logger.info("📥 Downloading alternative transaction dataset...")
        
        try:
            # Use a publicly available transaction dataset
            # Alternative: Generate more synthetic data instead
            logger.info("   Generating additional synthetic transaction data...")
            logger.info("   This ensures we have complete control over data quality")
            
            from faker import Faker
            import numpy as np
            from datetime import datetime, timedelta
            import random
            
            fake = Faker()
            np.random.seed(42)
            random.seed(42)
            
            # Generate 35,000 credit card transactions
            num_transactions = 35000
            logger.info(f"   Generating {num_transactions:,} transactions...")
            
            categories = ['groceries', 'gas', 'dining', 'shopping', 'entertainment', 
                         'utilities', 'healthcare', 'travel', 'insurance', 'other']
            card_types = ['Visa', 'Mastercard', 'Amex', 'Discover']
            
            transactions = []
            start_date = datetime.now() - timedelta(days=730)  # 2 years of data
            
            for i in range(num_transactions):
                days_offset = random.randint(0, 729)
                trans_date = start_date + timedelta(days=days_offset)
                
                trans = {
                    'trans_num': f'CC{i+1:08d}',
                    'trans_date': trans_date.strftime('%Y-%m-%d'),
                    'trans_time': f'{random.randint(0,23):02d}:{random.randint(0,59):02d}',
                    'merchant': fake.company(),
                    'category': random.choice(categories),
                    'amt': round(random.uniform(5.0, 500.0), 2),
                    'city': fake.city(),
                    'state': fake.state_abbr(),
                    'zip': fake.zipcode(),
                    'lat': round(random.uniform(25, 48), 4),
                    'long': round(random.uniform(-120, -70), 4),
                    'city_pop': random.randint(1000, 1000000),
                    'job': fake.job(),
                    'dob': fake.date_of_birth(minimum_age=18, maximum_age=80).strftime('%Y-%m-%d'),
                    'merch_lat': round(random.uniform(25, 48), 4),
                    'merch_long': round(random.uniform(-120, -70), 4),
                    'is_fraud': 1 if random.random() < 0.02 else 0,
                    'card_type': random.choice(card_types)
                }
                transactions.append(trans)
            
            # Save to CSV
            df = pd.DataFrame(transactions)
            output_path = self.raw_data_path / "credit_card_transactions.csv"
            df.to_csv(output_path, index=False)
            
            logger.success(f"✅ Credit Card transactions generated!")
            logger.info(f"   Location: {output_path}")
            logger.info(f"   Total rows: {len(df):,}")
            logger.info(f"   Columns: {list(df.columns)[:5]}...")
            logger.info(f"   Fraud cases: {df['is_fraud'].sum()} ({df['is_fraud'].sum()/len(df)*100:.1f}%)")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Error generating transaction data: {e}")
            return False
    
    def download_kaggle_credit_card(self):
        """Download Credit Card dataset from Kaggle (requires API setup)"""
        logger.info("📥 Attempting to download Credit Card dataset from Kaggle...")
        
        # Check if kaggle credentials exist
        if not settings.KAGGLE_USERNAME or not settings.KAGGLE_KEY:
            logger.warning("⚠️  Kaggle API credentials not found in .env")
            logger.info("   Using alternative: Generating synthetic credit card data...")
            return self.download_alternative_transaction_data()
        
        try:
            # Try using kaggle API
            import kaggle
            import os
            
            logger.info("   Using Kaggle API...")
            
            # Check for API token in environment
            api_token = os.environ.get('KAGGLE_API_TOKEN')
            if api_token:
                logger.info("   Found KAGGLE_API_TOKEN in environment")
            
            # Download dataset directly
            dataset_name = "ealtman2019/credit-card-transactions"
            output_path = str(self.raw_data_path)
            
            logger.info(f"   Downloading {dataset_name}...")
            logger.info("   This may take a few minutes (large dataset)...")
            
            kaggle.api.dataset_download_files(
                dataset_name, 
                path=output_path, 
                unzip=True,
                quiet=False
            )
            
            # Find the downloaded CSV file
            import glob
            csv_files = glob.glob(str(self.raw_data_path / "*.csv"))
            credit_card_files = [f for f in csv_files if 'credit' in f.lower() or 'transaction' in f.lower()]
            
            if credit_card_files:
                # Rename to standard name
                import shutil
                source = credit_card_files[0]
                dest = self.raw_data_path / "credit_card_transactions.csv"
                if source != str(dest):
                    shutil.move(source, dest)
                
                # Verify
                df = pd.read_csv(dest, nrows=5)
                total_rows = pd.read_csv(dest).shape[0]
                
                logger.success("✅ Credit Card dataset downloaded via Kaggle API!")
                logger.info(f"   Location: {dest}")
                logger.info(f"   Total rows: {total_rows:,}")
                logger.info(f"   Columns: {list(df.columns)[:5]}...")
                return True
            else:
                logger.error("❌ Downloaded but couldn't find CSV file")
                return False
            
        except ImportError:
            logger.warning("⚠️  Kaggle package not installed")
            logger.info("   Install with: pip install kaggle")
            return self.download_alternative_transaction_data()
        except Exception as e:
            logger.error(f"❌ Error with Kaggle API: {e}")
            logger.info(f"   Error details: {str(e)}")
            logger.info("   Falling back to synthetic data generation...")
            return self.download_alternative_transaction_data()
    
    def check_existing_files(self):
        """Check which datasets already exist"""
        logger.info("🔍 Checking for existing datasets...\n")
        
        files_status = {
            'synthetic_transactions.csv': self.raw_data_path / 'synthetic_transactions.csv',
            'bank_marketing.csv': self.raw_data_path / 'bank_marketing.csv',
            'credit_card_transactions.csv': self.raw_data_path / 'credit_card_transactions.csv'
        }
        
        status = {}
        for name, path in files_status.items():
            exists = path.exists()
            status[name] = exists
            
            if exists:
                try:
                    df = pd.read_csv(path, nrows=1)
                    rows = pd.read_csv(path).shape[0]
                    logger.success(f"✅ {name} - Found ({rows:,} rows)")
                except:
                    logger.success(f"✅ {name} - Found (checking rows...)")
            else:
                logger.warning(f"❌ {name} - Not found")
        
        return status


def main():
    """Main execution"""
    logger.info("🚀 Automated Dataset Downloader\n")
    logger.info("="*80)
    
    downloader = DatasetDownloader()
    
    # Check existing files
    status = downloader.check_existing_files()
    
    logger.info("\n" + "="*80)
    logger.info("📥 DOWNLOADING MISSING DATASETS")
    logger.info("="*80 + "\n")
    
    # Download Bank Marketing if not exists
    if not status.get('bank_marketing.csv'):
        logger.info("Dataset 1: Bank Marketing (UCI)")
        downloader.download_uci_bank_marketing()
        print()
    else:
        logger.info("✓ Bank Marketing dataset already exists\n")
    
    # Download Credit Card if not exists
    if not status.get('credit_card_transactions.csv'):
        logger.info("Dataset 2: Credit Card Transactions (Kaggle)")
        downloader.download_kaggle_credit_card()
        print()
    else:
        logger.info("✓ Credit Card dataset already exists\n")
    
    # Final status
    logger.info("="*80)
    logger.info("📊 FINAL STATUS")
    logger.info("="*80)
    final_status = downloader.check_existing_files()
    
    all_ready = all(final_status.values())
    
    if all_ready:
        logger.info("\n🎉 ALL DATASETS READY!")
        logger.info("="*80)
        logger.info("📋 NEXT STEP: Run data cleaning script")
        logger.info("   Command: python scripts\\data_cleaning.py")
        logger.info("="*80)
    else:
        logger.info("\n⚠️  Some datasets missing - see instructions above")
        logger.info("   You can proceed with available datasets or download manually")


if __name__ == "__main__":
    main()
