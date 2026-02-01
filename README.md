# PsyFi - AI-Powered Behavioral Finance Coach

## 🎯 Project Overview
PsyFi is an intelligent financial coaching system that leverages Machine Learning to analyze spending behavior, detect cognitive biases, and provide personalized financial guidance. Built with a focus on behavioral finance principles, it helps users improve their financial discipline through data-driven insights.

## 🚀 Core Features

### Machine Learning Models (90% of Intelligence)
1. **Spending Persona Classifier** - Identifies user spending patterns and personality types
2. **Overspending Risk Predictor** - Forecasts likelihood of budget overruns
3. **Anomaly Detector** - Identifies unusual spending behavior
4. **Trend Analyzer** - Analyzes spending patterns over time
5. **Bias Pattern Detector** - Identifies cognitive biases in financial decisions
6. **Financial Discipline Scorer** - Generates composite health score

### Behavioral Biases Detected
- **Loss Aversion** - Disproportionate fear of financial losses
- **Present Bias** - Preference for immediate gratification
- **Mental Accounting** - Inconsistent treatment of money
- **Anchoring Bias** - Over-reliance on reference prices
- **Confirmation Bias** - Seeking validating information

### AI Integration (10% - Support Only)
- Gemini API for human-readable nudge generation
- Natural language explanations of ML predictions

## 🏗️ Technology Stack

### Backend
- **Framework**: FastAPI (Modern, fast, auto-documented)
- **Database**: SQLite (Lightweight, zero-config)
- **ORM**: SQLAlchemy

### Machine Learning
- **Core**: scikit-learn, pandas, numpy
- **Models**: Random Forest, Isolation Forest, K-Means, Time Series Analysis
- **Optimization**: Optimized for 8GB RAM systems

### AI
- **API**: Google Gemini (Minimal usage for text generation)

## 📁 Project Structure

```
PsyFi/
├── app/                          # FastAPI application
│   ├── main.py                   # Application entry point
│   ├── config.py                 # Configuration management
│   ├── database.py               # Database connection
│   ├── models/                   # SQLAlchemy models
│   ├── routers/                  # API endpoints
│   ├── services/                 # Business logic
│   └── schemas/                  # Pydantic schemas
├── data/                         # Data storage
│   ├── raw/                      # Raw datasets
│   ├── processed/                # Cleaned data
│   └── demo/                     # Demo data for testing
├── ml_models/                    # Machine Learning
│   ├── training/                 # Model training scripts
│   ├── saved_models/             # Trained model files
│   ├── evaluation/               # Model metrics
│   └── preprocessing/            # Data preprocessing
├── scripts/                      # Utility scripts
│   ├── data_collection.py        # Fetch datasets
│   ├── data_cleaning.py          # Clean and prepare data
│   └── synthetic_data.py         # Generate synthetic data
├── tests/                        # Test suite
│   ├── test_models.py            # ML model tests
│   ├── test_api.py               # API endpoint tests
│   └── test_services.py          # Service tests
├── docs/                         # Documentation
├── requirements.txt              # Dependencies
├── .env.example                  # Environment template
└── README.md                     # This file
```

## 🔧 Setup Instructions

### Prerequisites
- Python 3.9+
- 8GB RAM minimum
- pip package manager

### Installation

1. **Clone/Navigate to project**
```bash
cd c:\Users\batma\OneDrive\Desktop\PsyFi
```

2. **Create virtual environment**
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment**
```bash
copy .env.example .env
# Edit .env with your API keys
```

5. **Initialize database**
```bash
python scripts/init_database.py
```

6. **Run data collection & training**
```bash
python scripts/data_collection.py
python scripts/data_cleaning.py
python ml_models/training/train_all_models.py
```

7. **Start the server**
```bash
uvicorn app.main:app --reload
```

8. **Access API documentation**
```
http://localhost:8000/docs
```

## 📊 Dataset Information

**Target Size**: 50K-80K rows (optimized for 8GB RAM)
**Sources**: Real financial datasets + synthetic data
**Parameters**: 7-10 key features for ML training

*Detailed dataset information will be updated after collection phase*

## 🧪 Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=app --cov-report=html
```

## 📚 API Documentation

Once running, interactive API documentation available at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## 🎓 Academic Project Details

**Developed as**: Final Year Project
**Goal**: Demonstrate advanced ML, behavioral finance, and software engineering skills
**Focus**: Maximum ML implementation, minimal AI dependency

## 📝 License

This is an academic project for educational purposes.

## 👥 Contributors

*Project developed by [Your Name/Team]*

---

**Status**: 🚧 Under Development - Phase 1 Complete
