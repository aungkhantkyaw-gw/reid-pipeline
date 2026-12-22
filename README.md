# Standalone video ReID pipeline

The local recording import page and HTTP API demux submitted recordings with PyAV/FFmpeg, decode RGB frames with NVDEC, and write detection windows, track crops and checkpoints to PostgreSQL. After recording indexing, the worker embeds current person and vehicle crops and reports pending, searchable, failed and skipped outcomes. The job reaches complete after recording indexing, all supported current outcomes and the Scene receipt succeed. Scene indexing is delivered in DLP-05.

## Run locally

Use a CUDA-enabled NVIDIA system with compatible PyTorch/TorchVision and PyNvVideoCodec, PostgreSQL with pgvector, and Node.js. Provide the local TorchScript detector artifact and its class-label sidecar. The detector manifest contains `artifact`, `sha256`, `labels` and `labels_sha256`. Paths can be relative to the manifest. Optional `input_height` and `min_score` configure the model input geometry and score floor.

The pinned source detector loads with PyTorch 2.14.0 and TorchVision 0.29.0. Its serialized graph requires a TorchScript operator that PyTorch 2.11 lacks. The setup below uses the official CUDA 12.6 builds on Windows. The source project uses the same versions from the `cu132` index with CUDA 13.2.

In PowerShell, set the database URL to a dedicated database whose owner can initialize the schema and pgvector extension. The backend uses the fixed `reid_pipeline` schema.

```powershell
python -m venv .venv
$Python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $Python -m pip install torch==2.14.0+cu126 torchvision==0.29.0+cu126 --index-url https://download.pytorch.org/whl/cu126
& $Python -m pip install -e ".[cuda,test]"
$env:REID_DATABASE_URL = '<your local pgvector database URL>'
$env:REID_MEDIA_ROOT = 'data'
$env:REID_DETECTOR_MANIFEST = '<path to local detector manifest.json>'
& $Python -m reid_pipeline.api
```

Run the frontend in a second terminal.

```powershell
cd apps/web
npm ci
npm run dev
```

Open [the local import page](http://127.0.0.1:3000). The HTTP API is on `127.0.0.1:8080` and exposes `GET /v1/capabilities`, `POST /v1/imports`, `GET /v1/imports` and `GET /v1/imports/{job_id}`. Submit multipart `file`, `source_key` and optional `recorded_start` with an explicit UTC offset. The browser accepts recording start in local time and sends the corresponding UTC instant. When changing ports, set `REID_API_PORT` in both terminals and `REID_WEB_PORT` in the backend terminal.

## Configure and verify ReID (DLP-02)

For imports, set `REID_MODEL_MANIFEST` to a direct-resize manifest paired with its local TorchScript files. The pinned [fixture manifest](tests/fixtures/dlp02/reid-manifest.json) names the Market1501 and VeRi artifacts from the source project. Copy that manifest alongside the two model files. The target uses its own PostgreSQL database and local media store. The pinned person artifact was exported for logical CUDA device 0. Keep REID_CUDA_DEVICE at 0 when using that artifact. On a multi-GPU workstation, set CUDA_VISIBLE_DEVICES before launching the service to make the desired GPU logical device 0.

```powershell
$env:REID_MODEL_MANIFEST = '<path to direct-resize reid-manifest.json>'
$env:REID_TEST_MODEL_MANIFEST = $env:REID_MODEL_MANIFEST
$env:REID_TEST_DATABASE_URL = '<dedicated local pgvector test database URL>'
& $Python -m pytest -q -rs tests/test_identity_outcomes.py
```

TC14 runs both pinned models on CUDA and compares the saved-crop pathway with the shared inference call used for reference crops. The remaining cases use PostgreSQL, with a controlled Scene receipt for completion checks.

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

[Confirmed implementation plan](docs/dev-loop-plan.md)
