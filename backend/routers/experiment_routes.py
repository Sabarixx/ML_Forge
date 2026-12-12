"""Experiment training, history retrieval, live prediction, and deletion routes."""

import json
import uuid
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from config import settings
from database import get_db
from ml.trainer import predict_from_artifact, train_experiment
from models import Dataset, Experiment, User
from rate_limit import rate_limit
from routers.auth_routes import get_current_user
from schemas import ExperimentResponse, PredictRequest, PredictResponse, TrainRequest

router = APIRouter()


def _dataset_display_name(dataset: Dataset | None) -> str:
    """Resolve display filename safely if dataset relationship is loaded."""
    if not dataset:
        return "Dataset"
    if dataset.original_filename:
        return dataset.original_filename
    parts = dataset.filename.split("_", 2)
    return parts[2] if len(parts) == 3 else dataset.filename


def _serialize_experiment(exp: Experiment) -> ExperimentResponse:
    """Hydrate DB row (including legacy rows missing metadata_json) into schema."""
    results = json.loads(exp.results)
    meta = json.loads(exp.metadata_json) if exp.metadata_json else {}
    task_type = exp.task_type or meta.get("task_type") or "classification"
    primary_metric = meta.get(
        "primary_metric",
        "f1" if task_type == "classification" else "r2",
    )

    best_model = exp.best_model or meta.get("best_model")
    if not best_model and results:
        fallback_key = "accuracy" if task_type == "classification" else "r2"
        best_model = max(
            results.keys(),
            key=lambda name: results[name].get(
                primary_metric, results[name].get(fallback_key, float("-inf"))
            ),
        )

    can_predict = bool(exp.model_path and Path(exp.model_path).exists())
    return ExperimentResponse(
        id=exp.id,
        experiment_id=exp.id,
        dataset_id=exp.dataset_id,
        dataset_name=_dataset_display_name(exp.dataset),
        target_column=exp.target_column,
        task_type=task_type,
        best_model=best_model,
        primary_metric=primary_metric,
        results=results,
        feature_columns=meta.get("feature_columns", []),
        dropped_columns=meta.get("dropped_columns", []),
        feature_importances=meta.get("feature_importances", []),
        feature_specs=meta.get("feature_specs", []),
        warnings=meta.get("warnings", []),
        can_predict=can_predict,
        created_at=exp.created_at,
    )


def _get_owned_experiment(db: Session, experiment_id: int, user_id: int) -> Experiment:
    """Load an experiment verifying ownership or raise 404."""
    exp = (
        db.query(Experiment)
        .filter(Experiment.id == experiment_id, Experiment.owner_id == user_id)
        .first()
    )
    if not exp:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Experiment not found",
        )
    return exp


@router.post(
    "/train",
    response_model=ExperimentResponse,
    dependencies=[Depends(rate_limit("experiments_train", max_requests=15, window_seconds=60))],
)
async def train_models(
    request: TrainRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Train 4 ML pipelines on a user's dataset and persist metrics + best model."""
    dataset = (
        db.query(Dataset)
        .filter(Dataset.id == request.dataset_id, Dataset.owner_id == current_user.id)
        .first()
    )
    if not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found",
        )

    file_path = settings.UPLOAD_DIR / dataset.filename
    if not file_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset file not found on storage. Please re-upload it.",
        )

    try:
        df = await run_in_threadpool(pd.read_csv, file_path)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not read CSV file: {exc}",
        )

    if request.target_column not in df.columns:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Column '{request.target_column}' not found in dataset",
        )

    artifact_path = settings.MODELS_DIR / f"exp_{current_user.id}_{uuid.uuid4().hex[:12]}.joblib"

    try:
        # Offload CPU-bound scikit-learn training off FastAPI's async event loop.
        run_output = await run_in_threadpool(
            train_experiment,
            df,
            request.target_column,
            request.task_type,
            request.test_size,
            artifact_path,
        )
    except ValueError as exc:
        artifact_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        artifact_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Training failed: {exc}",
        )

    meta = {
        "primary_metric": run_output["primary_metric"],
        "feature_columns": run_output["feature_columns"],
        "dropped_columns": run_output["dropped_columns"],
        "feature_importances": run_output["feature_importances"],
        "feature_specs": run_output["feature_specs"],
        "warnings": run_output["warnings"],
    }

    new_experiment = Experiment(
        owner_id=current_user.id,
        dataset_id=dataset.id,
        target_column=request.target_column,
        task_type=run_output["task_type"],
        best_model=run_output["best_model"],
        results=json.dumps(run_output["results"]),
        metadata_json=json.dumps(meta),
        model_path=str(artifact_path),
    )
    try:
        db.add(new_experiment)
        db.commit()
        db.refresh(new_experiment)
    except Exception:
        db.rollback()
        artifact_path.unlink(missing_ok=True)
        raise

    return _serialize_experiment(new_experiment)


@router.get("/", response_model=list[ExperimentResponse])
def list_experiments(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List saved experiments for the current user, newest first."""
    experiments = (
        db.query(Experiment)
        .filter(Experiment.owner_id == current_user.id)
        .order_by(Experiment.created_at.desc(), Experiment.id.desc())
        .all()
    )
    return [_serialize_experiment(exp) for exp in experiments]


@router.get("/{experiment_id}", response_model=ExperimentResponse)
def get_experiment(
    experiment_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Retrieve full details for a single owned experiment."""
    exp = _get_owned_experiment(db, experiment_id, current_user.id)
    return _serialize_experiment(exp)


@router.post("/{experiment_id}/predict", response_model=PredictResponse)
async def predict_with_experiment(
    experiment_id: int,
    request: PredictRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Generate a live prediction using the experiment's saved best pipeline."""
    exp = _get_owned_experiment(db, experiment_id, current_user.id)
    if not exp.model_path or not Path(exp.model_path).exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Trained model artifact is unavailable for this experiment.",
        )

    try:
        prediction_output = await run_in_threadpool(
            predict_from_artifact, Path(exp.model_path), request.features
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Prediction failed: {exc}",
        )

    return PredictResponse(experiment_id=exp.id, **prediction_output)


@router.delete("/{experiment_id}")
def delete_experiment(
    experiment_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Delete an experiment record and its saved model artifact."""
    exp = _get_owned_experiment(db, experiment_id, current_user.id)
    artifact = Path(exp.model_path) if exp.model_path else None

    db.delete(exp)
    db.commit()

    if artifact:
        artifact.unlink(missing_ok=True)
    return {"deleted": True, "id": experiment_id}
