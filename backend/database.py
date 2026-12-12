"""SQLAlchemy database engine, session factory, and schema initialization.

Centralizing DB setup guarantees consistent SQLite/PostgreSQL handling,
automatic foreign-key cascade enforcement on SQLite, and clean session teardown.
"""

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import declarative_base, sessionmaker

from config import settings

# Ensure local SQLite storage folder exists before connecting.
if settings.DATABASE_URL.startswith("sqlite"):
    settings.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    connect_args = {"check_same_thread": False}
else:
    connect_args = {}

engine = create_engine(settings.DATABASE_URL, connect_args=connect_args)


@event.listens_for(Engine, "connect")
def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
    """Enforce ON DELETE CASCADE and FK integrity on SQLite connections."""
    # Only apply PRAGMA to sqlite3 DBAPI connections.
    if type(dbapi_connection).__module__.startswith("sqlite3"):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Safe, idempotent additive columns for upgrading legacy mlforge.db files in-place.
_LEGACY_COLUMN_MIGRATIONS: dict[str, dict[str, str]] = {
    "datasets": {
        "original_filename": "VARCHAR",
        "row_count": "INTEGER",
        "column_count": "INTEGER",
        "columns_json": "TEXT",
    },
    "experiments": {
        "task_type": "VARCHAR DEFAULT 'classification'",
        "best_model": "VARCHAR",
        "metadata_json": "TEXT",
        "model_path": "VARCHAR",
    },
}


def ensure_schema(target_engine: Engine | None = None) -> None:
    """Create missing tables and backfill newly added columns on existing DBs."""
    bind_engine = target_engine or engine
    Base.metadata.create_all(bind=bind_engine)

    inspector = inspect(bind_engine)
    existing_tables = set(inspector.get_table_names())
    with bind_engine.begin() as conn:
        for table_name, columns in _LEGACY_COLUMN_MIGRATIONS.items():
            if table_name not in existing_tables:
                continue
            existing_cols = {col["name"] for col in inspector.get_columns(table_name)}
            for col_name, col_type in columns.items():
                if col_name not in existing_cols:
                    conn.execute(
                        text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_type}")
                    )


def get_db():
    """FastAPI dependency providing a scoped SQLAlchemy session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
