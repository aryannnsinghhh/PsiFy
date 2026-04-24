# PsyFi - AI-Powered Behavioral Finance Coach

PsyFi is a behavioral-finance project that combines ML inference and Gemini-supported coaching text to detect risky spending patterns, explain likely bias triggers, and suggest interventions like a 24-hour challenge.

## Current Status (April 2026)

- FastAPI backend is implemented and running with working API routes.
- Transaction save + behavioral analysis flow is implemented.
- Portal flow is implemented: signup, login, history, summary report, delete/clear history.
- Friction challenge flow is implemented (wait-24h challenge lifecycle and scoring bonus).
- Gemini coaching integration is implemented with local fallback when API is unavailable.
- Demo frontend pages are implemented and served by backend routes under `/demo/*`.

## Technology Stack

### Backend
- FastAPI
- SQLAlchemy
- SQLite
- Pydantic

### Machine Learning
- scikit-learn specialist models
- PyTorch hybrid Spiral LSTM
- pandas, numpy, scipy, joblib

### AI Support Layer
- Google GenAI SDK (`google-genai`)

## Key Features

- Real-time transaction behavioral analysis
- Persona + bias-oriented nudging
- Psychological insight text generation
- 24-hour challenge intervention for high-risk behavior
- Personalized spending summary reports (`all`, `week`, `today`)
- Transaction history filters and deletion controls

## Project Structure

```text
PsyFi/
|-- app/
|   |-- main.py
|   |-- config.py
|   |-- database.py
|   |-- api/
|   |   `-- v1/
|   |       |-- predict.py
|   |       `-- portal.py
|   |-- services/
|   |   |-- inference_engine.py
|   |   |-- gemini_coach.py
|   |   |-- challenge_service.py
|   |   `-- report_service.py
|   |-- schemas/
|   |   |-- predict.py
|   |   `-- portal.py
|   |-- models/
|   |   `-- database_models.py
|   `-- static/
|       |-- index.html
|       |-- login.html
|       `-- signup.html
|-- scripts/
|   |-- init_database.py
|   |-- download_datasets.py
|   |-- data_collection.py
|   |-- synthetic_data.py
|   |-- data_cleaning.py
|   |-- train_models.py
|   `-- train_spiral_lstm.py
|-- ml_models/
|   |-- training/
|   `-- saved_models/
|-- data/
|-- requirements.txt
|-- .env.example
`-- README.md
```

## Setup (Windows PowerShell)

### Prerequisites
- Python 3.9+
- pip
- 8 GB RAM recommended for local training

### Installation

1. Open project folder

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

Recommended `.env` values for Gemini integration:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-1.5-flash
```

5. Initialize database

```powershell
python scripts\init_database.py
```

## Model Training (If Artifacts Are Missing)

The inference engine expects model artifacts in `ml_models/saved_models/`.
If missing, run:

```powershell
python scripts\download_datasets.py
python scripts\data_collection.py
python scripts\synthetic_data.py
python scripts\data_cleaning.py
python scripts\train_models.py
python scripts\train_spiral_lstm.py
```

## Run the Application

```powershell
uvicorn app.main:app --reload
```

### Backend URLs

- `http://127.0.0.1:8000/`
- `http://127.0.0.1:8000/health`
- `http://127.0.0.1:8000/docs`
- `http://127.0.0.1:8000/redoc`

### Demo Frontend URLs (served by FastAPI)

- `http://127.0.0.1:8000/demo`
- `http://127.0.0.1:8000/demo/portal`
- `http://127.0.0.1:8000/demo/login`
- `http://127.0.0.1:8000/demo/signup`

## API Route Summary

### Predict API (`/api/v1/predict`)

- `POST /save` - save transaction only
- `POST /analyze` - run behavioral analysis + coaching response
- `POST /challenges/wait-24h` - create/retrieve wait-24h challenge

### Portal API (`/api/v1/portal`)

- `POST /signup` - create user account
- `POST /login` - login user
- `GET /{user_id}/history?scope=all|week|today` - fetch transaction history
- `DELETE /{user_id}/history` - clear full history and linked records
- `DELETE /{user_id}/history/{transaction_id}` - delete one transaction and linked records
- `POST /{user_id}/report?scope=all|week|today` - generate personalized summary + general nudge

## Gemini Behavior

- Gemini text generation is used for coaching and summary nudges.
- If Gemini is unavailable or key/model fails, PsyFi returns deterministic fallback text.
- Runtime model normalization is handled in service code for availability-safe calls.

## Testing

No committed `tests/` directory is present yet.

- Running `pytest` currently may return no discovered tests.
- Add test files under `tests/` before enabling CI coverage gates.

## Troubleshooting

### PowerShell script execution blocked

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Dependency import errors

```powershell
python -m pip install -r requirements.txt
python -c "import fastapi, uvicorn, sklearn, torch, google.genai; print('deps_ok')"
```

### Route confusion (`/demo/*` returns 404 on static server)

- Run pwsh command: C:/Users/batma/anaconda3/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
- `/demo/*` routes are backend routes and require FastAPI on port 8000.
- If you run a separate static server (for example on 5173), open static files directly such as `/index.html`, `/login.html`, and `/signup.html`.

## License

Academic project for educational purposes.

## Contributors

Project developed by the PsyFi team.
