"""
Database Initialization Script
Creates all database tables
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.database import engine, Base
from app.models import User, Transaction, Prediction, BiasDetection, FinancialDisciplineScore, SpendingPersona
from loguru import logger


def init_database():
    """Initialize database by creating all tables"""
    try:
        logger.info("Creating database tables...")
        Base.metadata.create_all(bind=engine)
        logger.success("✅ Database tables created successfully!")
        
        # List created tables
        tables = Base.metadata.tables.keys()
        logger.info(f"Created tables: {', '.join(tables)}")
        
    except Exception as e:
        logger.error(f"❌ Error creating database: {e}")
        raise


if __name__ == "__main__":
    init_database()
