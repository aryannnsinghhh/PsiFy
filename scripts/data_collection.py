"""
Data Collection Script
Fetches financial datasets from various sources
"""

import sys
from pathlib import Path
import pandas as pd
import requests
from loguru import logger
import json

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.config import settings


class DataCollector:
    """Collects financial data from multiple sources"""
    
    def __init__(self):
        self.raw_data_path = Path(settings.RAW_DATA_PATH)
        self.raw_data_path.mkdir(parents=True, exist_ok=True)
        
    def list_available_datasets(self):
        """
        Lists available real-world financial datasets
        Returns dataset information for user approval
        """
        datasets = [
            {
                "name": "Credit Card Transactions Dataset",
                "source": "Kaggle",
                "url": "https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions",
                "estimated_rows": "~24M (we'll use subset)",
                "subset_rows": "50,000-100,000",
                "format": "CSV",
                "parameters": [
                    "transaction_id", "date", "amount", "merchant", "category",
                    "card_type", "city", "state", "gender", "age"
                ],
                "completeness": "95%",
                "notes": "High quality, realistic transactions"
            },
            {
                "name": "Bank Marketing Dataset",
                "source": "UCI ML Repository",
                "url": "https://archive.ics.uci.edu/ml/datasets/bank+marketing",
                "estimated_rows": "~45,000",
                "format": "CSV",
                "parameters": [
                    "age", "job", "marital", "education", "balance",
                    "housing", "loan", "contact", "duration", "campaign"
                ],
                "completeness": "100%",
                "notes": "Complete dataset, good for demographic analysis"
            },
            {
                "name": "Personal Finance Transactions (Synthetic)",
                "source": "Generated",
                "url": "Local generation",
                "estimated_rows": "Configurable (suggest 30,000-50,000)",
                "format": "CSV/JSON",
                "parameters": [
                    "transaction_id", "user_id", "date", "amount", "category",
                    "merchant", "payment_method", "description", "is_recurring"
                ],
                "completeness": "100%",
                "notes": "Generated to include specific bias patterns"
            }
        ]
        
        return datasets
    
    def display_datasets(self):
        """Display available datasets in readable format"""
        datasets = self.list_available_datasets()
        
        logger.info("=" * 80)
        logger.info("📊 AVAILABLE FINANCIAL DATASETS")
        logger.info("=" * 80)
        
        for idx, ds in enumerate(datasets, 1):
            print(f"\n{idx}. {ds['name']}")
            print(f"   Source: {ds['source']}")
            print(f"   URL: {ds['url']}")
            print(f"   Estimated Rows: {ds['estimated_rows']}")
            if 'subset_rows' in ds:
                print(f"   We'll Use: {ds['subset_rows']} rows")
            print(f"   Format: {ds['format']}")
            print(f"   Completeness: {ds['completeness']}")
            print(f"   Parameters: {', '.join(ds['parameters'][:5])}...")
            print(f"   Notes: {ds['notes']}")
        
        logger.info("\n" + "=" * 80)
        logger.info("💡 RECOMMENDATION FOR 8GB RAM SYSTEM:")
        logger.info("   • Dataset 1 (Credit Card): 50,000 rows")
        logger.info("   • Dataset 2 (Bank Marketing): 45,000 rows")
        logger.info("   • Dataset 3 (Synthetic): 30,000 rows")
        logger.info("   • TOTAL: ~125,000 rows (within optimal range)")
        logger.info("=" * 80)
        
        return datasets
    
    def download_kaggle_dataset(self, dataset_name, file_name, max_rows=50000):
        """
        Download dataset from Kaggle (requires Kaggle API setup)
        """
        try:
            logger.info(f"Downloading {dataset_name} from Kaggle...")
            
            # Check if Kaggle credentials are configured
            if not settings.KAGGLE_USERNAME or not settings.KAGGLE_KEY:
                logger.warning("⚠️  Kaggle credentials not configured in .env")
                logger.info("To download from Kaggle:")
                logger.info("1. Create account at https://www.kaggle.com")
                logger.info("2. Go to Account > API > Create New API Token")
                logger.info("3. Add credentials to .env file")
                return None
            
            # Kaggle API would be used here
            # For now, return None to indicate manual download needed
            logger.warning("Manual download required - see instructions above")
            return None
            
        except Exception as e:
            logger.error(f"Error downloading dataset: {e}")
            return None
    
    def save_dataset_info(self):
        """Save dataset information to JSON for reference"""
        datasets = self.list_available_datasets()
        
        info_path = self.raw_data_path / "datasets_info.json"
        with open(info_path, 'w') as f:
            json.dump(datasets, f, indent=2)
        
        logger.success(f"✅ Dataset info saved to {info_path}")


def main():
    """Main execution"""
    collector = DataCollector()
    
    logger.info("🚀 Starting Data Collection Process\n")
    
    # Display available datasets
    datasets = collector.display_datasets()
    
    # Save dataset information
    collector.save_dataset_info()
    
    logger.info("\n" + "="*80)
    logger.info("📋 NEXT STEPS:")
    logger.info("="*80)
    logger.info("1. Review the datasets above")
    logger.info("2. Decide which datasets to use")
    logger.info("3. For Kaggle datasets: Setup Kaggle API credentials in .env")
    logger.info("4. Run this script again to download, OR")
    logger.info("5. Manually download and place in data/raw/ folder")
    logger.info("6. We'll generate synthetic data to supplement")
    logger.info("\n💬 Inform your teammate which datasets you want to proceed with!")
    logger.info("="*80)


if __name__ == "__main__":
    main()
