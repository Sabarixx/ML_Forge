"""Dataset upload, validation, path-traversal safety, preview, and delete tests."""

from config import settings
from tests.conftest import signup_user


def test_upload_preview_list_and_delete_dataset(test_env):
    client = test_env["client"]
    upload_dir = test_env["upload_dir"]
    token = signup_user(client, "datauser@example.com")
    headers = {"Authorization": f"Bearer {token}"}

    csv_bytes = (
        b"age,city,salary,purchased\n"
        b"25,Mumbai,45000,no\n"
        b"32,Delhi,72000,yes\n"
        b",Chennai,51000,no\n"
    )
    upload = client.post(
        "/datasets/upload",
        headers=headers,
        files={"file": ("customers.csv", csv_bytes, "text/csv")},
    )
    assert upload.status_code == 201, upload.text
    payload = upload.json()
    assert payload["original_filename"] == "customers.csv"
    assert payload["rows"] == 3
    assert payload["columns"] == ["age", "city", "salary", "purchased"]
    assert payload["missing_values"]["age"] == 1
    assert (upload_dir / payload["filename"]).exists()

    listed = client.get("/datasets/", headers=headers)
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert listed.json()[0]["row_count"] == 3

    preview = client.get(f"/datasets/{payload['id']}/preview", headers=headers)
    assert preview.status_code == 200
    prev_data = preview.json()
    assert prev_data["suggested_tasks"]["purchased"] == "classification"
    assert prev_data["preview_rows"][2]["age"] is None  # NaN -> JSON null

    deleted = client.delete(f"/datasets/{payload['id']}", headers=headers)
    assert deleted.status_code == 200
    assert not (upload_dir / payload["filename"]).exists()
    assert client.get("/datasets/", headers=headers).json() == []


def test_upload_sanitizes_traversal_and_leaves_no_orphans_on_error(test_env):
    client = test_env["client"]
    upload_dir = test_env["upload_dir"]
    token = signup_user(client, "sec@example.com")
    headers = {"Authorization": f"Bearer {token}"}

    # Traversal filename resolves safely inside upload_dir
    csv_ok = b"x,y\n1,a\n2,b\n"
    res_ok = client.post(
        "/datasets/upload",
        headers=headers,
        files={"file": ("../../etc/passwd_trick.csv", csv_ok, "text/csv")},
    )
    assert res_ok.status_code == 201
    stored_name = res_ok.json()["filename"]
    assert ".." not in stored_name
    assert "/" not in stored_name and "\\" not in stored_name
    assert (upload_dir / stored_name).exists()

    client.delete(f"/datasets/{res_ok.json()['id']}", headers=headers)
    assert list(upload_dir.iterdir()) == []

    # Reject non-CSV extension without writing disk artifacts
    bad_ext = client.post(
        "/datasets/upload",
        headers=headers,
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400
    assert list(upload_dir.iterdir()) == []

    # Reject empty file
    empty_file = client.post(
        "/datasets/upload",
        headers=headers,
        files={"file": ("empty.csv", b"", "text/csv")},
    )
    assert empty_file.status_code == 400
    assert list(upload_dir.iterdir()) == []

    # Reject single-column CSV and ensure invalid file is removed
    one_col = client.post(
        "/datasets/upload",
        headers=headers,
        files={"file": ("single.csv", b"only_col\n1\n2\n", "text/csv")},
    )
    assert one_col.status_code == 400
    assert list(upload_dir.iterdir()) == []


def test_upload_size_limit_returns_413_and_cleans_partial(test_env, monkeypatch):
    client = test_env["client"]
    upload_dir = test_env["upload_dir"]
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 64)

    token = signup_user(client, "quota@example.com")
    big_csv = b"a,b\n" + (b"12345,67890\n" * 20)
    res = client.post(
        "/datasets/upload",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("too_big.csv", big_csv, "text/csv")},
    )
    assert res.status_code == 413
    assert list(upload_dir.iterdir()) == []


def test_dataset_ownership_isolation(client):
    token_a = signup_user(client, "owner@example.com")
    token_b = signup_user(client, "intruder@example.com")

    up = client.post(
        "/datasets/upload",
        headers={"Authorization": f"Bearer {token_a}"},
        files={"file": ("private.csv", b"f1,label\n1,yes\n2,no\n", "text/csv")},
    )
    ds_id = up.json()["id"]

    assert (
        client.get(
            f"/datasets/{ds_id}/preview",
            headers={"Authorization": f"Bearer {token_b}"},
        ).status_code
        == 404
    )
    assert (
        client.delete(
            f"/datasets/{ds_id}",
            headers={"Authorization": f"Bearer {token_b}"},
        ).status_code
        == 404
    )
