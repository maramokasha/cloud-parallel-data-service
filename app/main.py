import base64
import binascii
import hmac
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse, Response
from fastapi.staticfiles import StaticFiles
from google.api_core.exceptions import NotFound
from google.cloud import dataproc_v1, firestore, storage

APP_DIR = Path(__file__).parent
ROOT_DIR = APP_DIR.parent
JOBS_DIR = ROOT_DIR / "jobs"
DATA_DIR = Path(os.getenv("LOCAL_DATA_DIR", "/tmp/cpds-data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

BUCKET = os.getenv("GCS_BUCKET", "")
PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "")
REGION = os.getenv("DATAPROC_REGION", "us-central1")
USE_FIRESTORE = os.getenv("USE_FIRESTORE", "true").lower() == "true"
SPARK_RUNTIME_VERSION = os.getenv("SPARK_RUNTIME_VERSION", "2.2")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))
APP_USERNAME = os.getenv("APP_USERNAME", "")
APP_PASSWORD = os.getenv("APP_PASSWORD", "")
APP_ORIGIN = os.getenv(
    "APP_ORIGIN",
    "https://cloud-parallel-data-processing-service-723631929985.us-central1.run.app"
)

OPERATIONS = {
    "profile", "clean", "kmeans", "classification", "regression",
    "correlation", "aggregation"
}

app = FastAPI(title="Cloud-Based Parallel Data Processing Service")
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")

@app.middleware("http")
async def basic_auth(request, call_next):
    if not APP_USERNAME or not APP_PASSWORD:
        return Response(
            "Application authentication is not configured.",
            status_code=503
        )

    auth_header = request.headers.get("Authorization", "")

    try:
        scheme, encoded = auth_header.split(" ", 1)

        if scheme.lower() != "basic":
            raise ValueError("Invalid authentication scheme")

        decoded = base64.b64decode(
            encoded, validate=True
        ).decode("utf-8")

        username, separator, password = decoded.partition(":")

        valid = (
            bool(separator)
            and hmac.compare_digest(username, APP_USERNAME)
            and hmac.compare_digest(password, APP_PASSWORD)
        )

    except (ValueError, UnicodeDecodeError, binascii.Error):
        valid = False

    if not valid:
        return Response(
            "Authentication required.",
            status_code=401,
            headers={
                "WWW-Authenticate":
                'Basic realm="Cloud Data Processing Service"'
            }
        )

    return await call_next(request)


def now():
    return datetime.now(timezone.utc).isoformat()


def storage_client():
    return storage.Client(project=PROJECT or None)

def create_resumable_upload_url(
    object_name: str,
    content_type: str,
    size: int
):
    if not BUCKET:
        raise RuntimeError("GCS_BUCKET is not configured.")

    blob = storage_client().bucket(BUCKET).blob(object_name)

    return blob.create_resumable_upload_session(
        content_type=content_type,
        size=size,
        origin=APP_ORIGIN,
        timeout=600,
    )   


def firestore_client():
    if not USE_FIRESTORE or not PROJECT:
        return None
    return firestore.Client(project=PROJECT)


def save_record(collection, record_id, record):
    client = firestore_client()
    if client:
        client.collection(collection).document(record_id).set(record)
        return
    path = DATA_DIR / f"{collection}.json"
    items = json.loads(path.read_text()) if path.exists() else {}
    items[record_id] = record
    path.write_text(json.dumps(items, indent=2, default=str))


def get_record(collection, record_id):
    client = firestore_client()
    if client:
        snapshot = client.collection(collection).document(record_id).get()
        return snapshot.to_dict() if snapshot.exists else None
    path = DATA_DIR / f"{collection}.json"
    items = json.loads(path.read_text()) if path.exists() else {}
    return items.get(record_id)


def list_records(collection, limit=50):
    client = firestore_client()
    if client:
        docs = (
            client.collection(collection)
            .order_by("created_at", direction=firestore.Query.DESCENDING)
            .limit(limit).stream()
        )
        return [doc.to_dict() for doc in docs]
    path = DATA_DIR / f"{collection}.json"
    items = json.loads(path.read_text()) if path.exists() else {}
    return sorted(items.values(), key=lambda x: x.get("created_at", ""), reverse=True)[:limit]



def put_object(local_path: Path, object_name: str):
    if not BUCKET:
        return str(local_path)

    blob = storage_client().bucket(BUCKET).blob(object_name)

    # Enable resumable uploads using 8 MB chunks
    blob.chunk_size = 8 * 1024 * 1024

    blob.upload_from_filename(
        str(local_path),
        timeout=600
    )

    return f"gs://{BUCKET}/{object_name}"



def validate_and_preview(path: Path, ext: str):
    try:
        if ext == ".csv":
            frame = pd.read_csv(path)
        elif ext == ".json":
            try:
                frame = pd.read_json(path, lines=True)
            except ValueError:
                frame = pd.read_json(path)
        elif ext == ".parquet":
            frame = pd.read_parquet(path)
        else:
            raise ValueError("Only CSV, JSON, and Parquet are supported.")
        if frame.empty:
            raise ValueError("The dataset contains no rows.")
        return {
            "rows": int(len(frame)),
            "columns": int(len(frame.columns)),
            "column_names": [str(c) for c in frame.columns],
            "preview": json.loads(frame.head(10).to_json(orient="records", date_format="iso")),
            "missing_values": {str(k): int(v) for k, v in frame.isna().sum().items()},
            "duplicate_rows": int(frame.duplicated().sum()),
            "dtypes": {str(k): str(v) for k, v in frame.dtypes.items()},
            "dataset_size_bytes": int(path.stat().st_size),
        }
    except Exception as exc:
        raise ValueError(f"Could not read/validate dataset: {exc}") from exc


def ensure_spark_job_uploaded():
    if not BUCKET:
        raise RuntimeError("GCS_BUCKET is not configured.")
    spark_file = JOBS_DIR / "spark_job.py"
    if not spark_file.exists():
        raise RuntimeError("jobs/spark_job.py is missing from the deployed application.")
    blob = storage_client().bucket(BUCKET).blob("spark_jobs/spark_job.py")
    blob.upload_from_filename(str(spark_file), content_type="text/x-python")
    return f"gs://{BUCKET}/spark_jobs/spark_job.py"


@app.get("/", response_class=HTMLResponse)
def home():
    return (APP_DIR / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "project_configured": bool(PROJECT),
        "cloud_storage_configured": bool(BUCKET),
        "firestore_enabled": bool(USE_FIRESTORE and PROJECT),
        "dataproc_region": REGION,
    }

@app.post("/api/upload/session")
async def create_upload_session(
    filename: str = Form(...),
    size: int = Form(...)
):
    filename = Path(filename).name
    ext = Path(filename).suffix.lower()

    if ext not in {".csv", ".json", ".parquet"}:
        raise HTTPException(
            400,
            "Supported formats: CSV, JSON, and Parquet."
        )

    if size <= 0 or size > MAX_UPLOAD_BYTES:
        raise HTTPException(
            413,
            f"Maximum upload size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )

    if not BUCKET:
        raise HTTPException(
            503,
            "Cloud Storage is not configured."
        )

    dataset_id = str(uuid.uuid4())
    object_name = f"uploads/{dataset_id}/{filename}"

    try:
        upload_url = create_resumable_upload_url(
            object_name,
            "application/octet-stream",
            size
        )
    except Exception as exc:
        raise HTTPException(
            502,
            f"Could not create upload session: {exc}"
        ) from exc

    return {
        "dataset_id": dataset_id,
        "object_name": object_name,
        "upload_url": upload_url,
    }


@app.post("/api/upload/complete")
async def complete_upload(
    dataset_id: str = Form(...),
    object_name: str = Form(...),
    filename: str = Form(...),
    size: int = Form(...)
):
    filename = Path(filename).name
    ext = Path(filename).suffix.lower()

    if ext not in {".csv", ".json", ".parquet"}:
        raise HTTPException(
            400,
            "Supported formats: CSV, JSON, and Parquet."
        )

    if size <= 0 or size > MAX_UPLOAD_BYTES:
        raise HTTPException(
            413,
            f"Maximum upload size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )

    expected_object_name = f"uploads/{dataset_id}/{filename}"

    if object_name != expected_object_name:
        raise HTTPException(400, "Invalid upload reference.")

    if not BUCKET:
        raise HTTPException(503, "Cloud Storage is not configured.")

    blob = storage_client().bucket(BUCKET).blob(object_name)

    try:
        blob.reload(timeout=60)
    except NotFound:
        raise HTTPException(400, "Uploaded file was not found in Cloud Storage.")

    actual_size = int(blob.size or 0)

    if actual_size != size or actual_size > MAX_UPLOAD_BYTES:
        blob.delete()
        raise HTTPException(400, "Uploaded file size does not match.")

    local_path = DATA_DIR / f"{dataset_id}{ext}"

    try:
        blob.download_to_filename(str(local_path), timeout=600)

        info = validate_and_preview(local_path, ext)

        dataset = {
            "dataset_id": dataset_id,
            "filename": filename,
            "uri": f"gs://{BUCKET}/{object_name}",
            "created_at": now(),
            **info,
        }

        save_record("datasets", dataset_id, dataset)

        return dataset

    except ValueError as exc:
        blob.delete()
        raise HTTPException(400, str(exc)) from exc

    except Exception as exc:
        raise HTTPException(
            500,
            f"Could not complete dataset upload: {exc}"
        ) from exc

    finally:
        if local_path.exists():
            local_path.unlink()


@app.post("/api/upload")
async def upload_dataset(file: UploadFile = File(...)):
    filename = Path(file.filename or "dataset").name
    ext = Path(filename).suffix.lower()
    if ext not in {".csv", ".json", ".parquet"}:
        raise HTTPException(400, "Supported formats: CSV, JSON, and Parquet.")
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Maximum upload size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    dataset_id = str(uuid.uuid4())
    local_path = DATA_DIR / f"{dataset_id}{ext}"
    local_path.write_bytes(content)
    try:
        info = validate_and_preview(local_path, ext)
        uri = put_object(local_path, f"uploads/{dataset_id}/{filename}")
    except ValueError as exc:
        local_path.unlink(missing_ok=True)
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        local_path.unlink(missing_ok=True)
        raise HTTPException(502, f"Upload to Cloud Storage failed: {exc}") from exc

    dataset = {
        "dataset_id": dataset_id,
        "filename": filename,
        "format": ext[1:],
        "uri": uri,
        "created_at": now(),
        **info,
    }
    save_record("datasets", dataset_id, dataset)
    return dataset


@app.get("/api/datasets")
def datasets():
    return list_records("datasets")


@app.post("/api/jobs")
def create_job(
    dataset_id: str = Form(...),
    operation: str = Form(...),
    k: int = Form(3),
    target_column: str = Form(""),
    group_column: str = Form(""),
):
    dataset = get_record("datasets", dataset_id)
    if not dataset:
        raise HTTPException(404, "Dataset metadata not found. Upload the dataset again.")
    if operation not in OPERATIONS:
        raise HTTPException(400, f"Choose one of: {', '.join(sorted(OPERATIONS))}.")
    if operation == "kmeans" and not 2 <= k <= 10:
        raise HTTPException(400, "K-Means K must be between 2 and 10.")
    if operation in {"classification", "regression"} and not target_column:
        raise HTTPException(400, "Select a target column for supervised learning.")
    if operation == "aggregation" and not group_column:
        raise HTTPException(400, "Select a group-by column for aggregation.")

    job_id = str(uuid.uuid4())
    job = {
        "id": job_id,
        "dataset_id": dataset_id,
        "dataset_filename": dataset["filename"],
        "operation": operation,
        "parameters": {
            "k": k, "target_column": target_column, "group_column": group_column
        },
        "status": "QUEUED",
        "created_at": now(),
        "started_at": None,
        "completed_at": None,
        "error_message": None,
        "output_uri": f"gs://{BUCKET}/outputs/{job_id}/" if BUCKET else "",
        "batch_id": None,
    }
    save_record("jobs", job_id, job)

    if not BUCKET or not PROJECT:
        job["status"] = "FAILED"
        job["error_message"] = "Cloud execution is not configured. Set GCS_BUCKET and GOOGLE_CLOUD_PROJECT."
        job["completed_at"] = now()
        save_record("jobs", job_id, job)
        raise HTTPException(503, job["error_message"])

    try:
        spark_uri = ensure_spark_job_uploaded()
        batch_client = dataproc_v1.BatchControllerClient(
            client_options={"api_endpoint": f"{REGION}-dataproc.googleapis.com:443"}
        )
        batch_id = f"cpds-{job_id[:12]}"
        args = [
            dataset["uri"], job["output_uri"], operation, str(k),
            target_column, group_column,
        ]
        batch = dataproc_v1.Batch(
            pyspark_batch=dataproc_v1.PySparkBatch(
                main_python_file_uri=spark_uri,
                args=args,
            ),
            runtime_config=dataproc_v1.RuntimeConfig(
                version=SPARK_RUNTIME_VERSION,
                properties={
                    "spark.dynamicAllocation.enabled": "true",
                    "spark.dynamicAllocation.initialExecutors": "2",
                     "spark.dynamicAllocation.minExecutors": "2",
                     "spark.dynamicAllocation.maxExecutors": "2",
                },
            ),
        )
        parent = f"projects/{PROJECT}/locations/{REGION}"
        batch_client.create_batch(
            request={"parent": parent, "batch": batch, "batch_id": batch_id}
        )
        job["batch_id"] = batch_id
        job["status"] = "RUNNING"
        job["started_at"] = now()
        save_record("jobs", job_id, job)
        return job
    except Exception as exc:
        job["status"] = "FAILED"
        job["error_message"] = str(exc)
        job["completed_at"] = now()
        save_record("jobs", job_id, job)
        raise HTTPException(502, f"Could not submit Spark batch: {exc}") from exc


@app.get("/api/jobs")
def jobs():
    items = list_records("jobs")
    # Refresh active Dataproc batches so the history reflects current cloud state.
    refreshed = []
    for item in items:
        if item.get("batch_id") and item.get("status") in {"QUEUED", "RUNNING"}:
            item = job_status(item["id"])
        refreshed.append(item)
    return refreshed


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = get_record("jobs", job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    if job.get("batch_id") and job["status"] in {"QUEUED", "RUNNING"}:
        try:
            client = dataproc_v1.BatchControllerClient(
                client_options={"api_endpoint": f"{REGION}-dataproc.googleapis.com:443"}
            )
            name = f"projects/{PROJECT}/locations/{REGION}/batches/{job['batch_id']}"
            batch = client.get_batch(name=name)
            state = dataproc_v1.Batch.State(batch.state).name
            mapping = {
                "PENDING": "QUEUED", "RUNNING": "RUNNING",
                "SUCCEEDED": "COMPLETED", "FAILED": "FAILED",
                "CANCELLED": "FAILED", "CANCELLING": "RUNNING",
            }
            job["status"] = mapping.get(state, job["status"])
            if job["status"] == "RUNNING" and not job.get("started_at"):
                job["started_at"] = now()
            if job["status"] in {"COMPLETED", "FAILED"} and not job.get("completed_at"):
                job["completed_at"] = now()
            if job["status"] == "FAILED":
                job["error_message"] = batch.state_message or "Spark batch failed."
            save_record("jobs", job_id, job)
        except Exception as exc:
            job["poll_error"] = str(exc)
    return job


@app.get("/api/jobs/{job_id}/outputs")
def job_outputs(job_id: str):
    job = get_record("jobs", job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    if not BUCKET:
        return {"files": []}
    prefix = f"outputs/{job_id}/"
    files = []
    for blob in storage_client().list_blobs(BUCKET, prefix=prefix):
        leaf = blob.name.rsplit("/", 1)[-1]
        if leaf and not leaf.startswith("_") and not leaf.startswith(".") and not leaf.endswith(".crc"):
            files.append({
                "name": blob.name,
                "size": blob.size,
                "updated": blob.updated.isoformat() if blob.updated else None,
                "download_url": f"/api/jobs/{job_id}/download?object_name={quote(blob.name)}",
            })
    return {"files": files}


@app.get("/api/jobs/{job_id}/summary")
def job_summary(job_id: str):
    job = get_record("jobs", job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    if not BUCKET:
        return {"summaries": []}
    prefix = f"outputs/{job_id}/"
    summaries = []
    for blob in storage_client().list_blobs(BUCKET, prefix=prefix):
        leaf = blob.name.rsplit("/", 1)[-1]
        if not leaf.startswith("part-") or not (leaf.endswith(".json") or not "." in leaf):
            continue
        try:
            content = blob.download_as_text()
            for line in content.splitlines():
                if line.strip():
                    summaries.append(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            continue
    return {"summaries": summaries}


@app.get("/api/jobs/{job_id}/download")
def download_output(job_id: str, object_name: str):
    job = get_record("jobs", job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    expected_prefix = f"outputs/{job_id}/"
    if not object_name.startswith(expected_prefix) or ".." in object_name:
        raise HTTPException(400, "Invalid output object.")
    try:
        blob = storage_client().bucket(BUCKET).blob(object_name)
        data = blob.download_as_bytes()
    except NotFound as exc:
        raise HTTPException(404, "Output file not found.") from exc
    filename = object_name.rsplit("/", 1)[-1]
    return StreamingResponse(
        iter([data]),
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
