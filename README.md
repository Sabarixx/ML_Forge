# MLForge — Full-Stack Machine Learning Experimentation Platform

**MLForge** is an end-to-end machine learning experimentation workbench where users upload tabular CSV datasets, inspect inferred schemas and sample rows, benchmark four candidate scikit-learn pipelines simultaneously across **Classification** or **Regression**, compare metrics and feature importances visually, and run live single-row predictions against the persisted winning pipeline.

- **Live Web App:** [MLForge Workspace](https://ml-forge.onrender.com/app/)
- **Live API Docs:** [Swagger UI](https://ml-forge.onrender.com/docs)

---

## Core Capabilities

- **Authentication & Security:** JWT Bearer authentication (HS256), bcrypt password hashing with 8–72 char bounds, Swagger OAuth2 password flow (`/auth/token`) alongside JSON login (`/auth/login`), explicit CORS origin allowlisting, sliding-window rate limiting, and browser security headers.
- **CSV Upload & Schema Inspector:** Streaming size-bounded uploads (10 MB default), path-traversal sanitization, orphan cleanup on malformed CSVs, column dtype & null detection, task inference per column, and 8-row sample previews.
- **Leak-Free ML Pipeline (`scikit-learn`):**
  - Splits train/test data *before* fitting any transformers (`Pipeline` + `ColumnTransformer`).
  - Automatic detection of Classification vs. Regression (plus manual override).
  - Median imputation + `StandardScaler` on numeric features; mode imputation + `OneHotEncoder(handle_unknown="ignore")` on categoricals; automatic datetime expansion and identifier exclusion.
  - Evaluates **Logistic Regression / Ridge**, **Decision Tree**, **Random Forest**, and **KNN** with Stratified/K-Fold cross-validation, runtime tracking, and Random Forest feature importances.
- **Model Persistence & Live Inference:** Saves the winning refitted `Pipeline` via `joblib` and powers dynamic single-row predictions with class probabilities (`POST /experiments/{id}/predict`).
- **Interactive Vanilla Workspace:** Accessible responsive HTML/CSS/JS frontend with drag-and-drop CSV upload, dynamic target selector, grouped Chart.js benchmarks, experiment history persistence, inline delete confirmations, and XSS-safe DOM updates.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend API** | Python 3.11+, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.0 |
| **Database & Storage** | SQLite (with FK cascades & additive schema migration) / PostgreSQL via `DATABASE_URL`, `joblib` artifacts |
| **Machine Learning** | scikit-learn (`Pipeline`, `ColumnTransformer`), pandas, NumPy |
| **Security & Auth** | `python-jose` (HS256 JWT), `passlib` + `bcrypt`, per-IP sliding-window rate limiting |
| **Frontend** | Vanilla HTML5, CSS3, ES6+ JavaScript, Chart.js |
| **DevOps & CI** | Docker, Render Blueprint (`render.yaml`), GitHub Actions (`pytest` + Node JS syntax checks) |

---

## Project Structure

```text
ML_Forge/
├── backend/
│   ├── main.py                     # FastAPI entry point, CORS, lifespan, security headers
│   ├── config.py                   # Centralized settings, path anchoring, fail-fast prod secret check
│   ├── database.py                 # Engine, SQLite FK PRAGMA, idempotent additive migrations
│   ├── models.py                   # User, Dataset, Experiment ORM models with cascade FKs
│   ├── schemas.py                  # Pydantic v2 request/response contracts
│   ├── rate_limit.py               # Sliding-window per-IP rate limiter
│   ├── ml/trainer.py               # Leak-free ColumnTransformer + 4-model benchmark + joblib inference
│   ├── routers/
│   │   ├── auth_routes.py          # /auth/signup, /auth/login, /auth/token, /auth/me
│   │   ├── datasets_routes.py      # /datasets/upload, /datasets/, /datasets/{id}/preview, DELETE
│   │   └── experiment_routes.py    # /experiments/train, /experiments/, /{id}, /{id}/predict, DELETE
│   ├── tests/                      # Automated pytest suite
│   ├── .env.example                # Non-secret environment variable template
│   ├── pyproject.toml              # Pytest configuration
│   ├── requirements.txt            # Clean UTF-8 runtime dependencies
│   └── requirements-dev.txt        # Test dependencies (pytest, httpx)
├── frontend/
│   ├── index.html                  # Sign-in page
│   ├── signup.html                 # Registration page
│   ├── dashboard.html              # Workspace dashboard
│   ├── favicon.svg                 # Brand icon
│   ├── css/style.css               # Responsive design system
│   └── js/                         # api.js, auth.js, dashboard.js
├── Dockerfile
├── render.yaml
└── .github/workflows/ci.yml
```

---

## Local Development Setup

### Prerequisites
- Python **3.11+**
- Optional: Docker or Node.js for static JS syntax checks

### 1. Backend Setup

```bash
cd backend
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env
# Edit backend/.env and set a strong random SECRET_KEY

uvicorn main:app --reload --port 8000
```

Interactive Swagger docs are served at `http://127.0.0.1:8000/docs`.

### 2. Frontend Setup

Serve the `frontend/` directory with any static web server (avoid `file://` for clean CORS):

```bash
cd frontend
python -m http.server 5500
```

Open `http://127.0.0.1:5500/index.html`. On `localhost` / `127.0.0.1`, `frontend/js/api.js` automatically targets `http://127.0.0.1:8000`.

### 3. Running Tests

```bash
cd backend
pytest -v
```

### 4. Docker

```bash
docker build -t mlforge-api .
docker run --rm -p 8000:8000 -e ENVIRONMENT=production -e SECRET_KEY="$(openssl rand -hex 32)" mlforge-api
```

---

## API Reference

| Group | Method & Path | Description |
| :--- | :--- | :--- |
| **Health** | `GET /` | Service health check |
| **Auth** | `POST /auth/signup` | Create user (min 8-char password) and issue JWT |
| **Auth** | `POST /auth/login` | JSON authentication returning Bearer token |
| **Auth** | `POST /auth/token` | OAuth2 form endpoint backing Swagger UI Authorize |
| **Auth** | `GET /auth/me` | Fetch authenticated user profile |
| **Datasets** | `POST /datasets/upload` | Validate & store CSV (`<= 10 MB`), return schema stats |
| **Datasets** | `GET /datasets/` | List owned datasets |
| **Datasets** | `GET /datasets/{id}/preview` | Inspect dtypes, nulls, task suggestions, sample rows |
| **Datasets** | `DELETE /datasets/{id}` | Remove dataset, CSV file, and cascade experiment models |
| **Experiments** | `POST /experiments/train` | Train 4 pipelines (Classification or Regression) + save winner |
| **Experiments** | `GET /experiments/` | List experiment history |
| **Experiments** | `GET /experiments/{id}` | Fetch saved experiment metrics, importances, and specs |
| **Experiments** | `POST /experiments/{id}/predict` | Run live single-row inference with persisted winning pipeline |
| **Experiments** | `DELETE /experiments/{id}` | Delete experiment record and model `.joblib` artifact |

---

## Author

**Sabarish E** — B.E. Computer Science and Engineering, Sathyabama Institute of Science and Technology
[GitHub](https://github.com/Sabarixx) · Licensed under the [MIT License](LICENSE)
