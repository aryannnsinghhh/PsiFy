"""
Configuration Management
Loads settings from environment variables with sensible defaults
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import List
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # Application Settings
    APP_NAME: str = Field(default="PsyFi", env="APP_NAME")
    APP_VERSION: str = Field(default="1.0.0", env="APP_VERSION")
    DEBUG_MODE: bool = Field(default=True, env="DEBUG_MODE")
    LOG_LEVEL: str = Field(default="INFO", env="LOG_LEVEL")
    
    # API Configuration
    API_HOST: str = Field(default="0.0.0.0", env="API_HOST")
    API_PORT: int = Field(default=8000, env="API_PORT")
    API_RELOAD: bool = Field(default=True, env="API_RELOAD")
    
    # Database Configuration
    DATABASE_URL: str = Field(default="sqlite:///./psyfi.db", env="DATABASE_URL")
    DATABASE_ECHO: bool = Field(default=False, env="DATABASE_ECHO")
    
    # Gemini API (Minimal Usage)
    GEMINI_API_KEY: str = Field(default="", env="GEMINI_API_KEY")
    GEMINI_MODEL: str = Field(default="gemini-1.5-flash", env="GEMINI_MODEL")
    
    # Data Collection APIs
    ALPHA_VANTAGE_API_KEY: str = Field(default="", env="ALPHA_VANTAGE_API_KEY")
    NEWS_API_KEY: str = Field(default="", env="NEWS_API_KEY")
    
    # Kaggle API
    KAGGLE_USERNAME: str = Field(default="", env="KAGGLE_USERNAME")
    KAGGLE_KEY: str = Field(default="", env="KAGGLE_KEY")
    
    # ML Model Settings
    MODEL_PATH: str = Field(default="./ml_models/saved_models/", env="MODEL_PATH")
    TRAINING_DATA_PATH: str = Field(default="./data/processed/", env="TRAINING_DATA_PATH")
    RAW_DATA_PATH: str = Field(default="./data/raw/", env="RAW_DATA_PATH")
    
    # ML Hyperparameters (optimized for 8GB RAM)
    MAX_DATASET_ROWS: int = Field(default=80000, env="MAX_DATASET_ROWS")
    TRAIN_TEST_SPLIT: float = Field(default=0.8, env="TRAIN_TEST_SPLIT")
    RANDOM_STATE: int = Field(default=42, env="RANDOM_STATE")
    N_JOBS: int = Field(default=2, env="N_JOBS")
    BATCH_SIZE: int = Field(default=1000, env="BATCH_SIZE")
    
    # Behavioral Finance Thresholds
    HIGH_RISK_THRESHOLD: float = Field(default=0.7, env="HIGH_RISK_THRESHOLD")
    ANOMALY_SENSITIVITY: float = Field(default=0.05, env="ANOMALY_SENSITIVITY")
    MIN_DISCIPLINE_SCORE: float = Field(default=0.0, env="MIN_DISCIPLINE_SCORE")
    MAX_DISCIPLINE_SCORE: float = Field(default=100.0, env="MAX_DISCIPLINE_SCORE")
    
    # Security
    SECRET_KEY: str = Field(default="dev-secret-key-change-in-production", env="SECRET_KEY")
    ALGORITHM: str = Field(default="HS256", env="ALGORITHM")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=30, env="ACCESS_TOKEN_EXPIRE_MINUTES")
    
    # CORS Settings
    CORS_ORIGINS: List[str] = Field(
        default=["http://localhost:3000", "http://localhost:8000"],
        env="CORS_ORIGINS"
    )
    
    # Logging
    LOG_FILE_PATH: str = Field(default="./logs/psyfi.log", env="LOG_FILE_PATH")
    LOG_ROTATION: str = Field(default="10 MB", env="LOG_ROTATION")
    LOG_RETENTION: str = Field(default="30 days", env="LOG_RETENTION")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True


# Create global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Dependency to get settings instance"""
    return settings
