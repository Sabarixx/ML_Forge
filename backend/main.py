"""FastAPI entry point wiring configuration, security headers, DB, and routers."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import models  # noqa: F401  Ensure ORM tables register on Base before ensure_schema().
from config import BASE_DIR, settings
from database import ensure_schema
from routers import auth_routes, datasets_routes, experiment_routes


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize DB tables, additive schema migrations, and storage dirs cleanly."""
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_schema()
    yield


app = FastAPI(
    title="MLForge API",
    version="0.2.0",
    description="Full-stack machine learning experimentation and inference API.",
    lifespan=lifespan,
)

# Restrict origins explicitly so allow_credentials=True follows the CORS specification.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_origin_regex=settings.ALLOWED_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Attach baseline browser security headers to every API response."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    if request.url.path.startswith("/auth"):
        response.headers["Cache-Control"] = "no-store"
    return response


app.include_router(auth_routes.router, prefix="/auth", tags=["Auth"])
app.include_router(datasets_routes.router, prefix="/datasets", tags=["Datasets"])
app.include_router(experiment_routes.router, prefix="/experiments", tags=["Experiments"])


@app.get("/", tags=["Health"])
def health_check():
    """Confirm the service is up and expose basic non-sensitive version metadata."""
    return {"status": "MLForge running", "version": "0.2.0"}


FRONTEND_DIR = BASE_DIR.parent / "frontend"
if FRONTEND_DIR.is_dir():
    # Also serve the updated static workspace under /app so Render provides a same-origin UI.
    app.mount("/app", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
