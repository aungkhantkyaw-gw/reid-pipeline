# Standalone video ReID pipeline

Import recordings and search them by photo on one CUDA workstation. The worker demuxes files with PyAV/FFmpeg, decodes RGB frames with NVDEC and persists track crops, timestamps and FastReID outcomes. An import completes once recording indexing and all supported current crops succeed. Search uses only compatible current person or vehicle vectors.

[Compare the two pipelines and inspect the source map](docs/reid-isolation.md) · [Ingestion HLD](docs/reid-ingestion.svg) · [Search HLD](docs/reid-search.svg)

File ingestion uses Semantic VA ByteTrack and selects the tallest eligible sighting from confirmation onward. Existing imports keep their saved crops. Reimport old recordings to apply the new selection rule. The previous checkpoint format cannot resume under this tracker. Both FastReID routes use direct bicubic resize. New crops share one run directory at `data/crops/<import_job_id>/<track_key>.jpg`. A taller observation replaces that track’s JPEG. Existing hash-named files stay readable. An interrupted publication resumes from the same PostgreSQL schema at startup.

### Scene-assisted ReID

The two FastReID models and detector suffice for photo search. For the Semantic VA scene branch, install the additional Python dependencies in the same CUDA environment and use a trusted local copy of `nvidia/Cosmos-Embed1-448p`. Its processor and model include executable Python code.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[scene]"
# Optional when the model is already in the Hugging Face cache for this user.
$env:REID_SCENE_MODEL = 'D:\models\Cosmos-Embed1-448p'
```

Use the actual snapshot folder containing `config.json`, model weights, tokenizer and code. The default `auto` checks the local Hugging Face cache offline and keeps photo search available if Cosmos cannot load. An explicit path makes model loading required. Use `off` to disable the scene branch. Start the backend as usual and check `GET /v1/capabilities` after startup. When `scene.available` is true, import recordings to populate scene vectors. Older runs retain photo search. Scene-first search requires covered clips produced with the active model. Reimport existing footage for that coverage.

Uploaded search photos and derived vectors now persist in PostgreSQL for up to 24 hours after the most recent upload of the same image, subject to a shared 1 GB limit. Configure `REID_REFERENCE_TTL` in seconds and `REID_REFERENCE_MAX_BYTES` in bytes. Disposable MP4 previews use up to 512 MiB under `data/thumbnails/playback` in normal operation.

## Upgrade the recording and ReID tables

The backend installs the [recorded-file schema](docs/reid-isolation.md#postgresql-storage) in the **standalone** `reid_pipeline` database. Keep the Semantic VA database separate. The `track_appearance` name is retained for best-crop metadata. The only object embedding lives in `track_reid.embedding`.

1. Stop the previous worker. Back up an existing library before deployment. Keep the same media root, manifests and schema owner.
2. Deploy the updated project including both SQL files in `apps/backend/reid_pipeline`. For a packaged installation, reinstall the updated package. Use the existing backend launch command below.
3. Once the worker initializes, check `GET /v1/capabilities` and `GET /v1/imports`. The first startup migrates the original seven-table layout or the later layout with references, groups and staged crops in one transaction. No manual reset or reimport is required for compatible ReID data.

The upgrade moves current crop metadata, compatible results, pending writes, checkpoints, groups and clip metadata into the new layout. Populated legacy libraries retain their original tables under `legacy_*` for audit, including superseded revisions. Allow extra database space for that copy. An empty library retains no legacy tables. Existing query references keep their table. New imports populate file size and modification data in `indexed_files`. Old file metadata that was never measured is not fabricated. Media files stay at their existing paths.

To check that current crops and embeddings align in pgAdmin, run this in `reid_pipeline`. The expected count is zero.

```sql
SELECT count(*) AS mismatched_crops
FROM reid_pipeline.track_appearance a
LEFT JOIN reid_pipeline.track_reid r
  USING (run_id, track_key, crop_revision, crop_path, crop_px)
WHERE r.run_id IS NULL;
```

## Local Docker database and pgAdmin

From the repository root, start Docker Desktop and run `python scripts/setup_local_db.py`. This optional setup starts PostgreSQL 17 with pgvector and pgAdmin on loopback. It creates dedicated application and test databases and keeps both services' state in named volumes. The script creates passwords once in the Git-ignored `data/local-db` directory. Keep these files private and retain them across restarts.

Open [pgAdmin](http://127.0.0.1:55050) with `admin@reid.example.com` and the contents of `data/local-db/pgadmin.password`. Expand **Servers → ReID local** and use `data/local-db/reid.password` for the database role `reid_app`. The registered server uses `db:5432` inside Docker. Windows applications connect to `127.0.0.1:55432`.

In the local PowerShell session that runs the API or tests, set the two URLs with these commands.

```powershell
$dbPassword = (Get-Content -LiteralPath '.\data\local-db\reid.password' -Raw).Trim()
$env:REID_DATABASE_URL = "postgresql://reid_app:${dbPassword}@127.0.0.1:55432/reid_pipeline"
$env:REID_TEST_DATABASE_URL = "postgresql://reid_app:${dbPassword}@127.0.0.1:55432/reid_test"
```

Check services with `docker compose -f compose.local.yaml ps`. Stop them with `docker compose -f compose.local.yaml stop`. Rerun the setup script to start them again. Database initialization runs only on a fresh PostgreSQL volume.

### Remote CUDA workstation

Use host PostgreSQL on `127.0.0.1:5432` with the `vector` extension in `public` and support for `halfvec(2048)`. The Windows launcher uses only `reid_pipeline`. Starting the application requires no test database or Docker services.

After the Python setup below, place the detector manifest at `data\detector-manifest.json` and the FastReID manifest at `data\dlp02-models\reid-manifest.json` beside its models. With pgvector installed, the role `semantic_va` can initialize its own existing schema and tables without database-level `CREATE`. For a fresh database, the administrator can run the following once in `reid_pipeline`.

```sql
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;
CREATE SCHEMA IF NOT EXISTS reid_pipeline AUTHORIZATION semantic_va;
```

For an existing installation, restart the backend after updating it. The import form enables **Start import** when `/v1/capabilities` returns `import.available: true`.

From PowerShell in the project root, run the backend with one command. Replace `PASSWORD` with the URL-encoded PostgreSQL password. A password in a command can appear in shell history and process listings.

```powershell
.\.venv\Scripts\python.exe -m src.main --mode both --dsn "postgresql://semantic_va:PASSWORD@127.0.0.1:5432/reid_pipeline"
```

`--mode both` is the default and serves recording ingestion and ReID search together. The frontend runs separately. The same flags work with `-m reid_pipeline.api`. An explicit `--dsn` takes precedence over `REID_DATABASE_URL`. The two manifest defaults follow `REID_MEDIA_ROOT` (default `data`).

For a password prompt without a password in the command, use the optional Windows launcher.

```powershell
.\start-backend.cmd
```

Enter the PostgreSQL password when prompted. Choose `y` to save an encrypted credential for this Windows user on this machine in `%LOCALAPPDATA%\reid-pipeline\semantic_va-5432.xml`. Press Enter to use the password for this run only. To replace a saved password, run `.\start-backend.cmd --reset-password` and choose `y`. An existing `REID_DATABASE_URL` or `PGPASSWORD` bypasses the prompt and saved credential. Existing manifest environment variables override the default paths.

Check [capabilities](http://127.0.0.1:8080/v1/capabilities) for `import.available` and `reid.available` before importing. Start the frontend separately as shown below.

## Run locally

Use a CUDA-enabled NVIDIA system with compatible PyTorch/TorchVision and PyNvVideoCodec, PostgreSQL with pgvector, and Node.js. Provide the local TorchScript detector artifact and its class-label sidecar. The detector manifest contains `artifact`, `sha256`, `labels` and `labels_sha256`. Paths can be relative to the manifest. Recording ingestion and reference photos share the Semantic VA defaults of `input_height=640` and `min_score=0.35`. Explicit values in the detector manifest override these defaults.

The pinned source detector loads with PyTorch 2.14.0 and TorchVision 0.29.0. Its serialized graph requires a TorchScript operator that PyTorch 2.11 lacks. The setup below uses the official CUDA 12.6 builds on Windows. The source project uses the same versions from the `cu132` index with CUDA 13.2.

In PowerShell, set the database URL to a dedicated database whose owner can initialize the schema and pgvector extension. The backend uses the fixed `reid_pipeline` schema.

```powershell
python -m venv .venv
$Python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $Python -m pip install torch==2.14.0+cu126 torchvision==0.29.0+cu126 --index-url https://download.pytorch.org/whl/cu126
& $Python -m pip install -e ".[cuda,test]"
# Set REID_DATABASE_URL first using the appropriate database setup above.
$env:REID_MEDIA_ROOT = 'data'
$env:REID_DETECTOR_MANIFEST = '<path to local detector manifest.json>'
$env:REID_MODEL_MANIFEST = '<path to reid-manifest.json beside the two FastReID files>'
& $Python -m reid_pipeline.api
```

Run the frontend in a second terminal.

```powershell
cd apps/web
npm ci
npm run dev
```

Open [the local import page](http://127.0.0.1:3000). The HTTP API is on `127.0.0.1:8080` and exposes `GET /v1/capabilities`, `POST /v1/imports`, `GET /v1/imports` and `GET /v1/imports/{job_id}`. Submit multipart `file`, `source_key` and optional `recorded_start` with an explicit UTC offset. The browser accepts recording start in local time and sends the corresponding UTC instant. When changing ports, set `REID_API_PORT` in both terminals and `REID_WEB_PORT` in the backend terminal.

### Optional raw detections

`Settings.store_raw_detections` defaults to `False`, matching Semantic VA's `cv.store_raw_detections`. To enable it, set this variable in the backend PowerShell session before starting the usual launcher or `--dsn` command.

```powershell
$env:REID_STORE_RAW_DETECTIONS = 'true'
```

Each detection that passes the detector's class and score filters produces one `detections` row per sampled frame. The row includes the normalized xyxy box, score, class, detector identity, frame offset in seconds and nullable track key. `wall_ts` is processing time. `recorded_at` is the supplied recording start plus the frame offset, or null when the start is unknown.

The worker batches new observations with each checkpoint so overlapping windows and retries do not duplicate rows. A raw insert error logs a warning and skips that batch while normal clip, track and ReID processing continues. Raw rows can use substantial disk space. Set the variable to `'false'` and restart the backend to disable collection. Keep the same setting when resuming an unfinished import. Changing it does not backfill or remove existing data.

## Configure and verify ReID (DLP-02)

For imports, set `REID_MODEL_MANIFEST` to a direct-resize manifest paired with its local TorchScript files. The pinned [fixture manifest](tests/fixtures/dlp02/reid-manifest.json) names the Market1501 and VeRi artifacts from the source project. Copy that manifest alongside the two model files. The target uses its own PostgreSQL database and local media store. The pinned person artifact was exported for logical CUDA device 0. Keep REID_CUDA_DEVICE at 0 when using that artifact. On a multi-GPU workstation, set CUDA_VISIBLE_DEVICES before launching the service to make the desired GPU logical device 0.

```powershell
$env:REID_MODEL_MANIFEST = '<path to direct-resize reid-manifest.json>'
$env:REID_TEST_MODEL_MANIFEST = $env:REID_MODEL_MANIFEST
# Set REID_TEST_DATABASE_URL first using the appropriate database setup above.
& $Python -m pytest -q -rs tests/test_identity_outcomes.py
```

TC14 runs both pinned models on CUDA and compares the saved-crop pathway with the shared inference call used for reference crops. The remaining cases use PostgreSQL.

## Search an imported recording

Open [Search](http://127.0.0.1:3000/search), choose a JPEG or PNG, and select a detected person or vehicle. Choose a source, group or time range as needed. With Cosmos available, add a scene description and choose **ReID first** or **Scene first**. Leave the description empty for cosine similarity alone. Select **Find matches** and open a result to view the recorded occurrence. The [HTTP contract and diagrams](docs/reid-isolation.md) describe reference upload, search, snapshots and excerpts.

Run `python -m pytest -q tests/test_search.py tests/test_browser_progress.py` in the configured environment. The integration tests use the test database, deterministic detector and encoder fixtures, and real media encoding. Browser verification also requires the production web build and Chromium described below.

## Verify DLP-01

Set `REID_TEST_DATABASE_URL` to a dedicated local pgvector test database. The tests use isolated, temporary schemas and generate a finite B-frame fixture with PyAV. Run the frontend production build and set `REID_TEST_BROWSER` to a Chromium executable for the real browser progress check. GPU integration requires CUDA. The detector acceptance case additionally uses `REID_TEST_DETECTOR_MANIFEST` and `REID_TEST_DETECTOR_RECORDING` with a supported object in the first frame.

```powershell
npm --prefix apps/web test
npm --prefix apps/web run build
.venv\Scripts\python.exe -m pytest -q -rs
```

On a Windows CUDA workstation, run the two native DLP-01 acceptance cases from the repository root. The runner uses the checked-in sample recording and class labels. Provide the matching TorchScript detector from the project model store, or place it in `data/dlp01-verification/detector.pt` and omit `--detector-artifact`. The detector loader checks the artifact and label hashes against the checked-in manifest.

```powershell
& $Python .\scripts\verify_cuda.py --detector-artifact '<path to detector.pt>'
```

Set `$Python` to the CUDA-enabled environment's `python.exe`. The Python runner runs directly from PowerShell without loading a PowerShell script. The runner requires both TC4 and TC10 to pass and writes JUnit XML under `data/dlp01-verification`. For a custom fixture, set `REID_TEST_DETECTOR_MANIFEST` and `REID_TEST_DETECTOR_RECORDING` and run `pytest tests/test_native_video.py` directly.

[Original revision 1 plan](docs/dev-loop-plan.md) · [Current isolated scope](docs/reid-isolation.md)
