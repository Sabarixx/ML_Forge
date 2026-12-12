"""SQLAlchemy ORM models for MLForge users, datasets, and ML experiments."""

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from database import Base


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp (replaces deprecated utcnow)."""
    return datetime.now(timezone.utc)


class User(Base):
    """Registered platform user identified by a unique lowercase email."""

    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, nullable=False, index=True)
    hashed_password = Column(String, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    datasets = relationship(
        "Dataset", back_populates="owner", cascade="all, delete-orphan"
    )
    experiments = relationship(
        "Experiment", back_populates="owner", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<User id={self.id} email={self.email!r}>"


class Dataset(Base):
    """Uploaded CSV dataset metadata owned by a specific user."""

    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    filename = Column(String, nullable=False)
    original_filename = Column(String, nullable=True)
    row_count = Column(Integer, nullable=True)
    column_count = Column(Integer, nullable=True)
    columns_json = Column(Text, nullable=True)
    upload_date = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    owner = relationship("User", back_populates="datasets")
    experiments = relationship(
        "Experiment", back_populates="dataset", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Dataset id={self.id} name={self.original_filename or self.filename!r}>"


class Experiment(Base):
    """Recorded ML training run comparing candidate scikit-learn pipelines."""

    __tablename__ = "experiments"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    dataset_id = Column(
        Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    target_column = Column(String, nullable=False)
    task_type = Column(String, nullable=True, default="classification")
    best_model = Column(String, nullable=True)
    results = Column(Text, nullable=False)
    metadata_json = Column(Text, nullable=True)
    model_path = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    owner = relationship("User", back_populates="experiments")
    dataset = relationship("Dataset", back_populates="experiments")

    def __repr__(self) -> str:
        return f"<Experiment id={self.id} target={self.target_column!r} task={self.task_type!r}>"
