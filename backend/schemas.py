"""Pydantic request and response schemas ensuring strict API contracts."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class SignupRequest(BaseModel):
    """Payload for POST /auth/signup enforcing bcrypt-safe password bounds."""

    email: EmailStr
    password: str = Field(..., min_length=8, max_length=72)


class LoginRequest(BaseModel):
    """Payload for JSON POST /auth/login."""

    email: EmailStr
    password: str = Field(..., min_length=1, max_length=72)


class TokenResponse(BaseModel):
    """JWT access token envelope returned on login or registration."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int


class UserProfile(BaseModel):
    """Authenticated user profile returned by GET /auth/me."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    created_at: datetime


class DatasetSummary(BaseModel):
    """Dataset metadata item returned by GET /datasets/."""

    id: int
    filename: str
    original_filename: str
    row_count: int | None = None
    column_count: int | None = None
    columns: list[str] = Field(default_factory=list)
    upload_date: datetime


class DatasetUploadResponse(BaseModel):
    """Detailed parsing summary returned by POST /datasets/upload."""

    id: int
    filename: str
    original_filename: str
    rows: int
    columns: list[str]
    dtypes: dict[str, str]
    missing_values: dict[str, int]
    upload_date: datetime


class DatasetPreviewResponse(BaseModel):
    """Column introspection and sample rows for dataset preview and target picking."""

    id: int
    filename: str
    original_filename: str
    rows: int
    columns: list[str]
    dtypes: dict[str, str]
    missing_values: dict[str, int]
    unique_counts: dict[str, int]
    suggested_tasks: dict[str, str]
    preview_rows: list[dict[str, Any]]


class TrainRequest(BaseModel):
    """Training configuration sent to POST /experiments/train."""

    dataset_id: int = Field(..., gt=0)
    target_column: str = Field(..., min_length=1, max_length=200)
    task_type: Literal["auto", "classification", "regression"] = "auto"
    test_size: float = Field(0.2, ge=0.1, le=0.4)


class FeatureSpec(BaseModel):
    """Schema describing one input feature for dynamic live-prediction forms."""

    name: str
    kind: Literal["numeric", "categorical"]
    default: float | str
    min_value: float | None = None
    max_value: float | None = None
    options: list[str] = Field(default_factory=list)


class ExperimentResponse(BaseModel):
    """Full experiment record returned by train, history list, and detail endpoints."""

    id: int
    experiment_id: int
    dataset_id: int
    dataset_name: str
    target_column: str
    task_type: str
    best_model: str | None = None
    primary_metric: str
    results: dict[str, dict[str, float]]
    feature_columns: list[str] = Field(default_factory=list)
    dropped_columns: list[str] = Field(default_factory=list)
    feature_importances: list[dict[str, float | str]] = Field(default_factory=list)
    feature_specs: list[FeatureSpec] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    can_predict: bool = False
    created_at: datetime


class PredictRequest(BaseModel):
    """Feature map submitted to POST /experiments/{id}/predict."""

    features: dict[str, Any]


class PredictResponse(BaseModel):
    """Single-row prediction output returned from a persisted trained pipeline."""

    experiment_id: int
    model_name: str
    task_type: str
    target_column: str
    prediction: Any
    probabilities: dict[str, float] | None = None
