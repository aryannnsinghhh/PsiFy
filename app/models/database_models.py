"""
Database Models
SQLAlchemy ORM models for all database tables
"""

from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, ForeignKey, Text, JSON
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database import Base


class User(Base):
    """User model - stores user profile and preferences"""
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, index=True, nullable=False)
    email = Column(String(100), unique=True, index=True, nullable=False)
    full_name = Column(String(100))
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # User financial profile
    monthly_income = Column(Float, default=0.0)
    monthly_budget = Column(Float, default=0.0)
    risk_tolerance = Column(String(20), default="medium")  # low, medium, high
    financial_goals = Column(Text)
    
    # Relationships
    transactions = relationship("Transaction", back_populates="user", cascade="all, delete-orphan")
    predictions = relationship("Prediction", back_populates="user", cascade="all, delete-orphan")
    bias_detections = relationship("BiasDetection", back_populates="user", cascade="all, delete-orphan")
    processed_transactions = relationship("ProcessedTransaction", back_populates="user", cascade="all, delete-orphan")
    nudges = relationship("NudgeLog", back_populates="user", cascade="all, delete-orphan")


class Transaction(Base):
    """Transaction model - stores user spending transactions"""
    __tablename__ = "transactions"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    
    # Transaction details
    amount = Column(Float, nullable=False)
    category = Column(String(50), nullable=False, index=True)
    subcategory = Column(String(50))
    merchant = Column(String(100))
    description = Column(Text)
    payment_method = Column(String(30))  # credit_card, debit_card, cash, digital_wallet
    location = Column(String(100))
    
    # Timestamps
    transaction_date = Column(DateTime(timezone=True), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Analysis flags
    is_recurring = Column(Boolean, default=False)
    is_essential = Column(Boolean, default=False)
    is_anomaly = Column(Boolean, default=False)
    
    # Relationships
    user = relationship("User", back_populates="transactions")
    processed_rows = relationship("ProcessedTransaction", back_populates="source_transaction", cascade="all, delete-orphan")


class Prediction(Base):
    """Prediction model - stores ML model predictions"""
    __tablename__ = "predictions"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    
    # Prediction type and results
    prediction_type = Column(String(50), nullable=False)  # persona, overspending, anomaly, etc.
    prediction_value = Column(String(100))  # Predicted value/class
    confidence_score = Column(Float)  # Model confidence (0-1)
    
    # Model metadata
    model_name = Column(String(50))
    model_version = Column(String(20))
    
    # Additional details (JSON format for flexibility)
    details = Column(JSON)  # Store additional prediction details
    
    # Timestamps
    predicted_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    user = relationship("User", back_populates="predictions")


class BiasDetection(Base):
    """BiasDetection model - stores detected behavioral biases"""
    __tablename__ = "bias_detections"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    
    # Bias information
    bias_type = Column(String(50), nullable=False)  # loss_aversion, present_bias, etc.
    severity = Column(String(20))  # low, medium, high
    confidence = Column(Float)  # Detection confidence (0-1)
    
    # Context
    context = Column(Text)  # What triggered this bias detection
    evidence = Column(JSON)  # Supporting data/patterns
    
    # Recommendation
    nudge_generated = Column(Text)  # Personalized nudge/recommendation
    
    # Timestamps
    detected_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    user = relationship("User", back_populates="bias_detections")


class FinancialDisciplineScore(Base):
    """FinancialDisciplineScore model - stores discipline score history"""
    __tablename__ = "financial_discipline_scores"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    
    # Score components
    overall_score = Column(Float, nullable=False)  # 0-100
    spending_control_score = Column(Float)
    savings_consistency_score = Column(Float)
    budget_adherence_score = Column(Float)
    bias_resistance_score = Column(Float)
    
    # Analysis period
    period_start = Column(DateTime(timezone=True))
    period_end = Column(DateTime(timezone=True))
    
    # Timestamps
    calculated_at = Column(DateTime(timezone=True), server_default=func.now())


class SpendingPersona(Base):
    """SpendingPersona model - stores identified spending personas"""
    __tablename__ = "spending_personas"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    
    # Persona classification
    persona_type = Column(String(50), nullable=False)  # saver, spender, balanced, etc.
    confidence = Column(Float)
    
    # Persona characteristics (JSON)
    characteristics = Column(JSON)
    spending_patterns = Column(JSON)
    
    # Timestamps
    identified_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())


class ProcessedTransaction(Base):
    """Processed transaction feature snapshot used by inference/reporting."""
    __tablename__ = "processed_transactions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    source_transaction_id = Column(Integer, ForeignKey("transactions.id"), nullable=True, index=True)
    processed_features = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    user = relationship("User", back_populates="processed_transactions")
    source_transaction = relationship("Transaction", back_populates="processed_rows")


class NudgeLog(Base):
    """Stores quick nudges and report nudges for user history and summaries."""
    __tablename__ = "nudge_logs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    tone = Column(String(50), nullable=False)
    nudge_text = Column(Text, nullable=False)
    risk_score = Column(Float, default=0.0)
    source = Column(String(30), default="quick")
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    user = relationship("User", back_populates="nudges")


class FrictionChallenge(Base):
    """Intervention challenge lifecycle (e.g., wait-24-hours commitment)."""
    __tablename__ = "friction_challenges"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    transaction_id = Column(Integer, ForeignKey("transactions.id"), nullable=True, index=True)

    challenge_type = Column(String(30), default="wait_24h", nullable=False)
    status = Column(String(30), default="pending", nullable=False, index=True)

    amount = Column(Float, nullable=False)
    category = Column(String(50), nullable=False, index=True)
    merchant = Column(String(100), nullable=True, index=True)

    discipline_bonus = Column(Integer, default=0)
    details = Column(JSON, nullable=True)

    started_at = Column(DateTime(timezone=True), server_default=func.now(), index=True)
    expires_at = Column(DateTime(timezone=True), nullable=False, index=True)
    resolved_at = Column(DateTime(timezone=True), nullable=True)

    user = relationship("User")
    transaction = relationship("Transaction")
