# ReID ingestion and search

The standalone app owns its recording library, crops and PostgreSQL schema. Semantic VA at `d7606aa` is the source reference. Running the two pipelines requires no Semantic VA process, table, Python package or online model download.

## 1. Ingestion

[Earlier comparison before adding optional scene indexing](ingestion-comparison.svg). The Semantic VA column follows the resident recorded-file import with detection, appearance and ReID enabled. The separate ingestion process can run ReID directly after indexing. Branches show data dependencies and do not imply simultaneous GPU execution.

Both systems default to 2 fps detection, a 640 px input height and a 0.35 minimum score. The standalone detector manifest can override height and score for both recordings and reference photos. The two FastReID artifact hashes match across the manifests, but the person preprocessing versions differ. Keep those person vectors in separate comparison sets.

![Recorded video through detection and tracking to current identity outcomes](reid-ingestion.svg)

`POST /v1/imports` accepts a recording, a source identifier and an optional start with an offset. The worker demuxes the file, decodes frames on CUDA and samples against the original presentation clock. The detector preserves aspect ratio and returns normalized boxes. The detector uses the six source classes and the same antialiased bilinear resize to an even width, followed by uint8 rounding. ByteTrack associates by class and overlap. A 0.6 score can start a track. Lower scores can recover one. The defaults require two hits, at least 0.3 IoU and at most ten misses.

### Recorded-file behavior

- [Display clock](../apps/backend/reid_pipeline/recording_decode.py) and [ByteTrack](../apps/backend/reid_pipeline/bytetrack.py) are copied from Semantic VA. File frames use their display timestamps relative to the video stream start. The detector uses the last accepted timestamp for sampling, including the source's zero-time initialization behavior.
- [Crop selection](../apps/backend/reid_pipeline/tracking.py) starts on confirmation. Compare the rounded box height in original-frame pixels. Keep the earlier crop on ties. Truncate coordinates to integers, clip to the frame and skip crops smaller than four pixels on either axis. Save the selected frame offset and encode RGB at JPEG quality 92. The database stores this height in `track_appearance.crop_px` independently of the cropped area.
- [Window timing](../apps/backend/reid_pipeline/checkpoint.py) follows the decoded frames, including a detector sample on the closing boundary. Regular windows need eight frames. Keep per-class peak simultaneous counts, unique track IDs, paths, zone counts and dwell. Optional `REID_ZONES_PATH` points to the source YAML polygon format keyed by the recording's source identifier.
- With Cosmos loaded, each full five-second window samples eight evenly spaced RGB frames. The stride is four seconds. The worker embeds a 448 × 448 batch in bfloat16, normalizes the result and stores its vector and model identity beside the window metadata. Short recordings and the unfinished tail retain confirmed tracks without inventing a scene vector.
- On restart the worker rebuilds overlapping scene frames from a seek to the first saved frame. It replays the file if timing differs. The saved tracker, sampling clock and pipeline identity protect the boundary. Retry a stopped or incomplete job with **Retry import** or `POST /v1/imports/{job_id}/retry` after fixing the cause.
- Version 2 checkpoints retain ByteTrack state and the previous winning height. Old imports are left intact. Reimport a recording to apply the new tracking and crop rules to an earlier run. Version 1 checkpoints cannot resume under the new pipeline identity.

One transaction saves the winning JPEG in `crop_publication`, advances the current revision and commits the window and checkpoint. The worker verifies the digest, atomically replaces `crops/<job_id>/<track_key>.jpg` and clears the pending publication. A failed write can be replayed. Only the latest crop and ReID result are retained per run and track. Replacing the crop increments its revision, clears the old vector and queues fresh inference for supported classes. Old immutable JPEGs remain readable at their previous keys. Once the recording is indexed, the worker loads the saved JPEG and embeds up to four current crops at a time. Entering the embedding stage retries failed current revisions once. The write checks the job generation, track, revision and active model. Unsupported objects are skipped. A missing or failed supported outcome prevents completion.

### PostgreSQL storage

The schema lives in the standalone `reid_pipeline` database. The [DDL](../apps/backend/reid_pipeline/schema.sql) implements the recorded-file and ReID portion of Semantic VA. The job UUID doubles as the run UUID. Each import handles one video, and repeated imports may use the same camera name. The per-import `source_id` is the UUID rendered as text. `stream_id` holds the camera/source name.

| Tables | Role |
| --- | --- |
| `stream_runs`, `indexed_files`, `recording_times` | Recording URL relative to the media root, file metadata, operator-supplied time when duration is known |
| `recording_imports` | Pipeline identity, contiguous checkpoint, resume state, standalone queue status and claim generation |
| `clip_vectors`, `clip_cv` | Clip time range, optional 768-dimensional scene vector, counts, classes, zones and track IDs. A short tail or disabled scene branch stores a null vector. |
| `tracks`, `detections` | Confirmed tracks, path, timestamps and dwell. The optional raw detection table stays empty by default. |
| `track_appearance` | One selected crop per `(run_id, track_key)` with path, height, time, revision and checksum. No appearance embedding columns. |
| `track_reid` | One matching row with status, FastReID model ID, checkpoint hash, preprocessing version and `halfvec(2048)`. |
| `crop_publication` | Standalone recovery journal. Emptied after each successful JPEG publication. |
| `reid_query_references`, `stream_groups`, `stream_group_streams` | Reusable queries and named source lists |

The [search query](../apps/backend/reid_pipeline/ranking.py) joins `track_reid` to `track_appearance` on run and track, then to `stream_runs` on run and stream. It checks crop path, height, revision, supported class, file position and model compatibility. The standalone import receipt must confirm indexing and the active model. A legacy model fingerprint can identify an upgraded vector when the full fingerprint, checkpoint and preprocessing match. The operator can keep using the same API and photo search after an upgrade.

## 2. Search

![Reference photo through object selection and cosine ranking to verified media](reid-search.svg)

`POST /v1/references` accepts one JPEG or PNG in the `photo` field, up to 5 MiB and 20 megapixels. The service applies orientation, resizes with PIL bilinear to the configured detector height and even width, then keeps up to 100 valid boxes ordered by descending confidence. Boxes are normalized left, top, right, bottom. The UI selects a sole candidate automatically. For multiple candidates the operator picks a box or a list entry. An empty candidate list means there is no eligible object.

`POST /v1/search` accepts the returned reference UUID and a candidate ID scoped to it. The request below illustrates an inclusive recorded-time filter.

```json
{
  "reference_id": "c3537d32-baca-46d1-9ac8-27ffac29cb80",
  "candidate_id": 0,
  "source_keys": ["Lobby"],
  "since": "2026-12-21T09:00:00+06:30",
  "until": "2026-12-21T10:00:00+06:30",
  "top_k": 20
}
```

Omit `source_keys` for all sources. An empty list matches none. Alternatively, pass `streams` and/or `stream_groups`. Groups form a union intersected with any selected streams. Create or replace a named group using `POST /v1/stream-groups` with `{"name":"Lobby cameras","members":["Lobby"]}`. Use `GET /v1/stream-groups` to list them.

The default `clock="recorded"` uses the recording start plus the crop's original offset. `ingest` uses the ingestion wall clock and `capture` uses the local MEVA timestamp from a source name or uploaded filename such as `cam.2026-01-01.12-00-00.12-05-00.mp4`. Capture bounds preserve the camera wall clock, dropping any supplied UTC offset. An unknown start remains eligible only without time bounds. Matches require the same active model, family, checkpoint and preprocessing version. Car, bus and truck share a vehicle embedding space. Each hit is a track occurrence, and similarity is a retrieval score, not a probability of identity.

The query orders by cosine distance, import UUID and track number. The service checks up to 500 candidates for available media and returns up to `top_k` (1–100). A successful current crop can be searched while other crops are still processing. Match URLs resolve against the current revision. The excerpt is a silent H.264 MP4 covering up to five seconds on each side. The cue is relative to its start. An expired reference or changed match returns HTTP 410. PostgreSQL caches oriented RGB pixels, a metadata-free JPEG preview up to 1280 px, candidates and model-specific vectors. The default budget is 1 GB and the TTL is 24 hours. Uploading the same pixels with the same detector refreshes expiry. A match ID encodes the run, track and crop revision and survives restart. Playback verifies the current crop and recording and caches 960 px maximum-side H.264 previews with byte-range support.

### Scene ranking and API compatibility

A blank `scene_text` gives plain ReID cosine search. With a local Cosmos model, provide a description and choose `ranking_order`.

- `reid_first` retrieves up to five times the requested count, capped at 500, then uses reciprocal rank fusion with the nearest covering clip by midpoint. Uncovered hits keep their positions.
- `scene_first` selects relevant clips containing eligible objects, then orders tracks inside them by ReID distance. If media is missing the query widens both candidate sets up to 500. The matched crop determines the playback offset and reported cosine score in both orders.

The backend also accepts Semantic VA routes. Upload the `image` field to `POST /search/reid-images`, read candidates or preview via `GET /search/reid-images/{id}` or `GET /search/reid-images/{id}/image`, and submit `POST /search/reid` for a `hits` response. Open `GET /search/reid-objects/{id}/snapshot` or `GET /search/reid-objects/{id}/recording`. All routes retain loopback access controls.

## Pipeline comparison

| Concern | Ingestion | Search |
| --- | --- | --- |
| Input | Recorded video and source | JPEG/PNG and one detected object |
| Object selection | Tallest eligible crop after confirmation | Operator-selected box in the oriented photo |
| GPU scheduling | Worker yields between frames and batches | One waiting action, 30-second timeout |
| FastReID | Market1501 person or VeRi vehicle | Same loaded models and direct bicubic resize |
| Vector | L2-normalized 2,048 values persisted as halfvec | Normalize the query, compare compatible rows with cosine distance |
| Durable state | Recording, track, crop revision, outcome, checkpoint | Expiring PostgreSQL references, revision-bound media IDs |
| Output | Job progress and outcome counts | Ranked snapshots, source, time, excerpt and cue |

## Source map

| Semantic VA implementation | Standalone implementation | Isolation decision |
| --- | --- | --- |
| `src/main.py`, `src/core/ingestion.py`, `src/core/detect.py`, `src/core/crops.py` | [Worker](../apps/backend/reid_pipeline/ingest.py), [tracker](../apps/backend/reid_pipeline/tracking.py), [evidence](../apps/backend/reid_pipeline/database.py) | Keep crop revision, original file offset and source independently of the appearance worker. |
| `src/core/appearance_work.py`, `src/core/reid_work.py`, `src/core/reid_persistence.py` | [Current crop work](../apps/backend/reid_pipeline/identity_work.py), [schema](../apps/backend/reid_pipeline/schema.sql) | Keep `track_appearance` for crop metadata. Only `track_reid` stores object vectors. No appearance model, embedding or embedding status is required. |
| `src/core/reid_models.py`, `src/core/reid_routing.py` | [Shared encoder](../apps/backend/reid_pipeline/reid.py), [manifest](../tests/fixtures/dlp02/reid-manifest.json) | Use the pinned direct RGB resize contract for both flows. Height × width is 384 × 128 for people and 256 × 256 for vehicles. |
| `src/core/reid_search.py`, `src/api/routes.py` | [Search](../apps/backend/reid_pipeline/search.py), [media](../apps/backend/reid_pipeline/match_media.py), [API](../apps/backend/reid_pipeline/api.py), [page](../apps/web/app/search/page.js) | Reuse candidate ordering and media IDs. [Reference cache](../apps/backend/reid_pipeline/references.py) and [ranking](../apps/backend/reid_pipeline/ranking.py) use the standalone schema. |
| `src/clips.py`, `src/embed.py`, `src/core/search.py` | [Windows](../apps/backend/reid_pipeline/scene.py), [Cosmos](../apps/backend/reid_pipeline/cosmos.py) | Optional offline scene vectors and reciprocal rank fusion. |

The [original plan](dev-loop-plan.md) records the earlier combined scope. This isolated implementation removes the Scene completion dependency for new work. Existing database columns and previously finalized receipts are left intact. An older import marked `scene_pending` retains its historical state. Its compatible successful current vectors can be searched.
