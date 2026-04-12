# PsyFi - Intelligent Behavioral Finance Coach

PsyFi is a behavioral finance platform that combines machine learning models with lightweight AI explanations to detect risky spending behavior, identify bias patterns, and support better financial discipline.

## Current Status (April 2026)

- Core data pipeline is implemented: collection/generation, cleaning, feature engineering.
- Classical ML training pipeline is implemented (6 models).
- Hybrid sequence model pipeline is implemented (Spiral LSTM training and threshold tuning).
- FastAPI service is running with health endpoints and docs.
- Prediction routers/services are scaffolded but not yet implemented.

## Core ML Capabilities

### Classical Models
1. Spending persona classifier
2. Overspending risk predictor
3. Anomaly detector
4. Trend analyzer
5. Bias pattern detector
6. Financial discipline risk scorer

### Sequence Model
7. Hybrid Spiral LSTM for spending spiral risk detection

### Behavioral Signals Used
- Loss aversion
- Present bias
- Mental accounting
- Anchoring bias
- Confirmation bias

## Technology Stack

### Backend
- FastAPI
- SQLAlchemy
- SQLite

### Machine Learning
- pandas, numpy, scikit-learn, imbalanced-learn
- PyTorch (hybrid LSTM)
- joblib

### Data and Utilities
- requests, kaggle, faker
- loguru

### AI (Support Layer)
- Google Gemini API (text explanation only)

## Project Structure

```text
PsyFi/
|-- app/
|   |-- main.py
|   |-- config.py
|   |-- database.py
|   |-- models/
|   |   |-- database_models.py
|   |-- routers/              # currently empty scaffold
|   |-- services/             # currently empty scaffold
|   `-- schemas/              # currently empty scaffold
|-- data/
|   |-- raw/
|   |-- processed/
|   `-- demo/
|-- ml_models/
|   |-- training/
|   |   `-- hybrid_lstm.py
|   |-- saved_models/
|   |-- evaluation/
|   `-- preprocessing/
|-- scripts/
|   |-- init_database.py
|   |-- data_collection.py
|   |-- download_datasets.py
|   |-- synthetic_data.py
|   |-- data_cleaning.py
|   |-- train_models.py
|   `-- train_spiral_lstm.py
|-- requirements.txt
|-- .env.example
|-- CHANGES.md
|-- PROJECT_UNDERSTANDING.md
`-- README.md
```

## Setup (Windows PowerShell)

### Prerequisites
- Python 3.9+
- pip
- 8 GB RAM recommended

### Installation

1. Navigate to project

```powershell
cd c:\Users\batma\OneDrive\Desktop\PsyFi
```

2. Create and activate virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4. Configure environment variables

```powershell
Copy-Item .env.example .env
```

5. Initialize database

```powershell
python scripts\init_database.py
```

## Data Preparation and Training

Run these steps in order after environment setup.

1. Optional: auto-download missing public datasets

```powershell
python scripts\download_datasets.py
```

2. Optional: inspect configured datasets

```powershell
python scripts\data_collection.py
```

3. Generate synthetic data

```powershell
python scripts\synthetic_data.py
```

4. Clean and unify datasets

```powershell
python scripts\data_cleaning.py
```

5. Train classical models

```powershell
python scripts\train_models.py
```

6. Train/tune Spiral LSTM

```powershell
python scripts\train_spiral_lstm.py
```

## Saved Model Artifacts

Training generates artifacts in ml_models/saved_models, including:

- persona_classifier.joblib
- overspending_predictor.joblib
- anomaly_detector.joblib
- trend_analyzer.joblib
- bias_detector.joblib
- discipline_scorer.joblib
- spiral_lstm.pt
- spiral_lstm_meta.joblib
- training_metrics.json
- spiral_lstm_metrics.json

## Run the API

```powershell
uvicorn app.main:app --reload
```

Available endpoints:

- http://localhost:8000/
- http://localhost:8000/health
- http://localhost:8000/docs
- http://localhost:8000/redoc

## Testing

No committed tests directory is currently present in this workspace.

- Running pytest now will report no discovered tests.
- Add tests under a tests/ folder before using coverage gates in CI.

## Troubleshooting

If you get ModuleNotFoundError for fastapi, uvicorn, faker, or kaggle:

```powershell
python -m pip install -r requirements.txt
python -c "import fastapi, uvicorn, faker, kaggle; print('deps_ok')"
```

If PowerShell blocks activation scripts, run PowerShell as admin once:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## License

Academic project for educational purposes.

## Contributors

Project developed by Aryan and team.
