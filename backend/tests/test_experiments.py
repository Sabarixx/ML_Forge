"""End-to-end experiment API, persistence, inference, ownership, and DB migration tests."""

from pathlib import Path

from sqlalchemy import create_engine, text

from database import ensure_schema
from tests.conftest import signup_user


def test_full_classification_workflow_train_history_predict_delete(test_env):
    client = test_env["client"]
    token = signup_user(client, "ml@example.com")
    headers = {"Authorization": f"Bearer {token}"}

    rows = ["age,experience,track,hired"]
    for i in range(24):
        age = 21 + (i % 12)
        exp = i % 6
        track = "ML" if i % 2 == 0 else "Backend"
        hired = "yes" if (exp >= 3 or track == "ML" and age >= 26) else "no"
        rows.append(f"{age},{exp},{track},{hired}")

    up = client.post(
        "/datasets/upload",
        headers=headers,
        files={"file": ("candidates.csv", "\n".join(rows).encode(), "text/csv")},
    )
    assert up.status_code == 201
    dataset_id = up.json()["id"]

    trained = client.post(
        "/experiments/train",
        headers=headers,
        json={"dataset_id": dataset_id, "target_column": "hired"},
    )
    assert trained.status_code == 200, trained.text
    exp = trained.json()
    assert exp["task_type"] == "classification"
    assert exp["best_model"] in exp["results"]
    assert exp["can_predict"] is True
    assert len(list(test_env["models_dir"].glob("*.joblib"))) == 1

    # History and detail endpoints return hydrated experiment
    history = client.get("/experiments/", headers=headers)
    assert history.status_code == 200
    assert len(history.json()) == 1
    assert history.json()[0]["id"] == exp["id"]

    detail = client.get(f"/experiments/{exp['id']}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["feature_columns"] == ["age", "experience", "track"]

    # Live prediction against saved winning pipeline
    pred = client.post(
        f"/experiments/{exp['id']}/predict",
        headers=headers,
        json={"features": {"age": 30, "experience": 5, "track": "ML"}},
    )
    assert pred.status_code == 200, pred.text
    assert pred.json()["prediction"] in {"yes", "no"}
    assert isinstance(pred.json()["probabilities"], dict)

    # Deleting dataset cascades DB experiment + cleans model & CSV artifacts
    del_ds = client.delete(f"/datasets/{dataset_id}", headers=headers)
    assert del_ds.status_code == 200
    assert list(test_env["upload_dir"].iterdir()) == []
    assert list(test_env["models_dir"].iterdir()) == []
    assert client.get("/experiments/", headers=headers).json() == []


def test_regression_end_to_end_and_missing_disk_csv_404(test_env):
    client = test_env["client"]
    token = signup_user(client, "reg@example.com")
    headers = {"Authorization": f"Bearer {token}"}

    rows = ["sqft,rooms,price"]
    for i in range(18):
        sqft = 800 + i * 120
        rooms = 2 + (i % 3)
        price = 50000 + sqft * 150 + rooms * 8000
        rows.append(f"{sqft},{rooms},{price}")

    up = client.post(
        "/datasets/upload",
        headers=headers,
        files={"file": ("housing.csv", "\n".join(rows).encode(), "text/csv")},
    )
    ds = up.json()

    trained = client.post(
        "/experiments/train",
        headers=headers,
        json={"dataset_id": ds["id"], "target_column": "price", "task_type": "auto"},
    )
    assert trained.status_code == 200
    exp_id = trained.json()["id"]
    assert trained.json()["task_type"] == "regression"

    pred = client.post(
        f"/experiments/{exp_id}/predict",
        headers=headers,
        json={"features": {"sqft": 1600, "rooms": 3}},
    )
    assert pred.status_code == 200
    assert isinstance(pred.json()["prediction"], (int, float))

    # Delete experiment cleans artifact without deleting dataset
    del_exp = client.delete(f"/experiments/{exp_id}", headers=headers)
    assert del_exp.status_code == 200
    assert list(test_env["models_dir"].iterdir()) == []

    # Simulate ephemeral cloud disk wipe -> clean 404 rather than unhandled 500
    (test_env["upload_dir"] / ds["filename"]).unlink()
    missing_train = client.post(
        "/experiments/train",
        headers=headers,
        json={"dataset_id": ds["id"], "target_column": "price"},
    )
    assert missing_train.status_code == 404


def test_experiment_ownership_isolation(client):
    token_a = signup_user(client, "alice_exp@example.com")
    token_b = signup_user(client, "bob_exp@example.com")

    csv_data = b"x1,x2,target\n" + b"\n".join(
        f"{i},{i * 2},{'a' if i % 2 == 0 else 'b'}".encode() for i in range(16)
    )
    up = client.post(
        "/datasets/upload",
        headers={"Authorization": f"Bearer {token_a}"},
        files={"file": ("ab.csv", csv_data, "text/csv")},
    )
    ds_id = up.json()["id"]

    exp_res = client.post(
        "/experiments/train",
        headers={"Authorization": f"Bearer {token_a}"},
        json={"dataset_id": ds_id, "target_column": "target"},
    )
    exp_id = exp_res.json()["id"]

    headers_b = {"Authorization": f"Bearer {token_b}"}
    assert client.post("/experiments/train", headers=headers_b, json={"dataset_id": ds_id, "target_column": "target"}).status_code == 404
    assert client.get(f"/experiments/{exp_id}", headers=headers_b).status_code == 404
    assert client.post(f"/experiments/{exp_id}/predict", headers=headers_b, json={"features": {"x1": 1, "x2": 2}}).status_code == 404
    assert client.delete(f"/experiments/{exp_id}", headers=headers_b).status_code == 404


def test_legacy_sqlite_schema_migrates_cleanly(tmp_path):
    legacy_db = tmp_path / "legacy.db"
    engine = create_engine(f"sqlite:///{legacy_db}")
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE users (id INTEGER PRIMARY KEY, email VARCHAR UNIQUE NOT NULL, hashed_password VARCHAR NOT NULL, created_at DATETIME)"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE datasets (id INTEGER PRIMARY KEY, owner_id INTEGER NOT NULL, filename VARCHAR NOT NULL, upload_date DATETIME)"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE experiments (id INTEGER PRIMARY KEY, owner_id INTEGER NOT NULL, dataset_id INTEGER NOT NULL, target_column VARCHAR NOT NULL, results VARCHAR NOT NULL, created_at DATETIME)"
            )
        )

    ensure_schema(engine)
    with engine.connect() as conn:
        ds_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(datasets)"))}
        exp_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(experiments)"))}
    engine.dispose()

    assert {"original_filename", "row_count", "column_count", "columns_json"} <= ds_cols
    assert {"task_type", "best_model", "metadata_json", "model_path"} <= exp_cols
