"""Dataset upload, inspection, listing, preview, and deletion endpoints."""

import json
import re
import uuid
from pathlib import Path, PurePath
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from config import settings
from database import get_db
from ml.trainer import infer_target_task
from models import Dataset, User
from routers.auth_routes import get_current_user
from schemas import DatasetPreviewResponse, DatasetSummary, DatasetUploadResponse

router = APIRouter()

_CHUNK_BYTES = 64 * 1024


def _display_name(dataset: Dataset) -> str:
    """Resolve a human-friendly CSV name even for legacy DB rows."""
    if dataset.original_filename:
        return dataset.original_filename
    parts = dataset.filename.split("_", 2)
    return parts[2] if len(parts) == 3 else dataset.filename


def _sanitize_csv_filename(raw_name: str | None) -> tuple[str, str]:
    """Validate CSV extension and strip directory traversal segments."""
    leaf = PurePath(raw_name or "").name.strip()
    if not leaf or not leaf.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only non-empty .csv files are supported.",
        )
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(leaf).stem).strip("._") or "dataset"
    return leaf, safe_stem[:80]


def _get_owned_dataset(db: Session, dataset_id: int, user_id: int) -> Dataset:
    """Fetch a dataset belonging to the authenticated user or raise 404."""
    dataset = (
        db.query(Dataset)
        .filter(Dataset.id == dataset_id, Dataset.owner_id == user_id)
        .first()
    )
    if not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found",
        )
    return dataset


def _read_csv_or_404(file_path: Path) -> pd.DataFrame:
    """Load an existing stored CSV or raise a clean 404/400 error."""
    if not file_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset file missing from storage. Please re-upload it.",
        )
    try:
        return pd.read_csv(file_path)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not read dataset CSV: {exc}",
        )


def _json_safe_preview(df: pd.DataFrame, n_rows: int = 8) -> list[dict[str, Any]]:
    """Serialize sample rows cleanly so NaN/NaT values become JSON null."""
    return json.loads(df.head(n_rows).to_json(orient="records", date_format="iso"))


@router.post(
    "/upload",
    response_model=DatasetUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_dataset(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Stream, size-check, validate, and persist a user's CSV dataset."""
    original_name, safe_stem = _sanitize_csv_filename(file.filename)
    stored_name = f"{current_user.id}_{uuid.uuid4().hex[:12]}_{safe_stem}.csv"

    upload_dir = settings.UPLOAD_DIR
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / stored_name

    # Stream upload in bounded chunks to prevent memory spikes and disk DoS.
    total_bytes = 0
    try:
        with open(file_path, "wb") as out_file:
            while True:
                chunk = await file.read(_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > settings.MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"CSV exceeds {settings.MAX_UPLOAD_MB} MB upload limit.",
                    )
                out_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded CSV file is empty.",
            )

        try:
            df = pd.read_csv(file_path)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Could not parse CSV: {exc}",
            )

        if len(df) < 1 or len(df.columns) < 2:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="CSV must contain at least 1 data row and 2 columns (features + target).",
            )
    except Exception:
        # Never leave orphan/invalid files behind on failed validation or size limits.
        file_path.unlink(missing_ok=True)
        raise

    columns = [str(col) for col in df.columns]
    new_dataset = Dataset(
        owner_id=current_user.id,
        filename=stored_name,
        original_filename=original_name,
        row_count=len(df),
        column_count=len(columns),
        columns_json=json.dumps(columns),
    )
    db.add(new_dataset)
    db.commit()
    db.refresh(new_dataset)

    return DatasetUploadResponse(
        id=new_dataset.id,
        filename=new_dataset.filename,
        original_filename=_display_name(new_dataset),
        rows=len(df),
        columns=columns,
        dtypes={str(col): str(dtype) for col, dtype in df.dtypes.items()},
        missing_values={str(col): int(val) for col, val in df.isnull().sum().items()},
        upload_date=new_dataset.upload_date,
    )


@router.get("/", response_model=list[DatasetSummary])
def list_datasets(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List datasets uploaded by the currently authenticated user, newest first."""
    datasets = (
        db.query(Dataset)
        .filter(Dataset.owner_id == current_user.id)
        .order_by(Dataset.upload_date.desc(), Dataset.id.desc())
        .all()
    )
    summaries: list[DatasetSummary] = []
    for ds in datasets:
        cols: list[str] = []
        if ds.columns_json:
            cols = json.loads(ds.columns_json)
        summaries.append(
            DatasetSummary(
                id=ds.id,
                filename=ds.filename,
                original_filename=_display_name(ds),
                row_count=ds.row_count,
                column_count=ds.column_count,
                columns=cols,
                upload_date=ds.upload_date,
            )
        )
    return summaries


@router.get("/{dataset_id}/preview", response_model=DatasetPreviewResponse)
def preview_dataset(
    dataset_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Inspect schema, missingness, target-task hints, and sample rows for a dataset."""
    dataset = _get_owned_dataset(db, dataset_id, current_user.id)
    df = _read_csv_or_404(settings.UPLOAD_DIR / dataset.filename)

    columns = [str(col) for col in df.columns]
    suggested_tasks = {str(col): infer_target_task(df[col]) for col in df.columns}

    return DatasetPreviewResponse(
        id=dataset.id,
        filename=dataset.filename,
        original_filename=_display_name(dataset),
        rows=len(df),
        columns=columns,
        dtypes={str(col): str(dtype) for col, dtype in df.dtypes.items()},
        missing_values={str(col): int(val) for col, val in df.isnull().sum().items()},
        unique_counts={str(col): int(df[col].nunique(dropna=True)) for col in df.columns},
        suggested_tasks=suggested_tasks,
        preview_rows=_json_safe_preview(df),
    )


@router.delete("/{dataset_id}")
def delete_dataset(
    dataset_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Delete an owned dataset, its CSV file, and any linked experiment artifacts."""
    dataset = _get_owned_dataset(db, dataset_id, current_user.id)
    model_paths = [
        Path(exp.model_path)
        for exp in dataset.experiments
        if exp.model_path
    ]
    csv_path = settings.UPLOAD_DIR / dataset.filename

    db.delete(dataset)
    db.commit()

    csv_path.unlink(missing_ok=True)
    for model_path in model_paths:
        model_path.unlink(missing_ok=True)

    return {"deleted": True, "id": dataset_id}
