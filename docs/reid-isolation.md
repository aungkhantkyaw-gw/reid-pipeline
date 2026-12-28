# ReID ingestion and search

The standalone app owns its recording library, crops and PostgreSQL schema. Semantic VA at `d7606aa` is the source reference. Running the two pipelines requires no Semantic VA process, table, Python package or online model download.

## 1. Ingestion

[Compare the two ingestion pipelines side by side](ingestion-comparison.svg). The Semantic VA column follows the resident recorded-file import with detection, appearance and ReID enabled. The separate ingestion process can run ReID directly after indexing. Branches show data dependencies and do not imply simultaneous GPU execution.

Both systems default to 2 fps detection, a 640 px input height and a 0.35 minimum score. The standalone detector manifest can override height and score for both recordings and reference photos. The two FastReID artifact hashes match across the manifests, but the person preprocessing versions differ. Keep those person vectors in separate comparison sets.

![Recorded video through detection and tracking to current identity outcomes](reid-ingestion.svg)

`POST /v1/imports` accepts a recording, a source identifier and an optional start with an offset. The worker demuxes the file, decodes frames on CUDA and samples against the original presentation clock. The detector preserves aspect ratio and returns normalized boxes. The detector uses the six source classes and the same antialiased bilinear resize to an even width, followed by uint8 rounding. ByteTrack associates by class and overlap. A 0.6 score can start a track. Lower scores can recover one. The defaults require two hits, at least 0.3 IoU and at most ten misses.

### Recorded-file behavior

- [Display clock](../apps/backend/reid_pipeline/recording_decode.py) and [ByteTrack](../apps/backend/reid_pipeline/bytetrack.py) are copied from Semantic VA. File frames use their display timestamps relative to the video stream start. The detector uses the last accepted timestamp for sampling, including the source's zero-time initialization behavior.
- [Crop selection](../apps/backend/reid_pipeline/tracking.py) starts on confirmation. Compare the rounded box height in original-frame pixels. Keep the earlier crop on ties. Truncate coordinates to integers, clip to the frame and skip crops smaller than four pixels on either axis. Save the selected frame offset and encode RGB at JPEG quality 92. The database stores this height in `height_px` independently of the cropped area.
- [Window timing](../apps/backend/reid_pipeline/checkpoint.py) follows the decoded frames, including a detector sample on the closing boundary. Regular windows need eight frames. Keep per-class peak simultaneous counts, unique track IDs, paths, zone counts and dwell. Optional `REID_ZONES_PATH` points to the source YAML polygon format keyed by the recording's source identifier.
- The standalone worker retains timestamps instead of building Cosmos input tensors. It flushes remaining evidence at EOF, including short recordings and retired tracks. File bytes, crop revisions and checkpoints remain in standalone storage.
- Version 2 checkpoints retain ByteTrack state and the previous winning height. Old imports are left intact. Reimport a recording to apply the new tracking and crop rules to an earlier run. Version 1 checkpoints cannot resume under the new pipeline identity.

The media store publishes a JPEG before a transaction advances the track's current revision, detection window and checkpoint. Once the recording is indexed, the worker loads the saved JPEG and embeds up to four current crops at a time. Entering the embedding stage retries failed current revisions once. The write checks the job generation, track, revision and active model. Unsupported objects are skipped. A missing or failed supported outcome prevents completion.

## 2. Search

![Reference photo through object selection and cosine ranking to verified media](reid-search.svg)

`POST /v1/references` accepts one JPEG or PNG in the `photo` field, up to 10 MiB and 16 megapixels. Orientation is applied before detection. Boxes are normalized left, top, right, bottom. The UI selects a sole candidate automatically. For multiple candidates the operator picks a box or a list entry. An empty candidate list means there is no eligible object.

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

Omit `source_keys` for all sources. An empty list matches none. Time is the recording start plus the crop's original offset. An unknown start remains eligible only without time bounds. Matches require the same active model, family, checkpoint and preprocessing version. Car, bus and truck share a vehicle embedding space. Each hit is a track occurrence, and similarity is a retrieval score, not a probability of identity.

The query orders by cosine distance and track UUID. The service checks up to 500 candidates for available media and returns up to `top_k` (1–100). A successful current crop can be searched while other crops are still processing. Match URLs resolve against the current revision. The excerpt is a silent H.264 MP4 covering up to five seconds on each side. The cue is relative to its start. An expired reference or changed match returns HTTP 410. Reference images and match handles are process-local, valid for up to 15 minutes, with capacity for four photos and 1,000 matches. Restarting clears them.

## Pipeline comparison

| Concern | Ingestion | Search |
| --- | --- | --- |
| Input | Recorded video and source | JPEG/PNG and one detected object |
| Object selection | Tallest eligible crop after confirmation | Operator-selected box in the oriented photo |
| GPU scheduling | Worker yields between frames and batches | One waiting action, 30-second timeout |
| FastReID | Market1501 person or VeRi vehicle | Same loaded models and direct bicubic resize |
| Vector | L2-normalized 2,048 values persisted as halfvec | Normalize the query, compare compatible rows with cosine distance |
| Durable state | Recording, track, crop revision, outcome, checkpoint | Read current rows, keep the query in memory |
| Output | Job progress and outcome counts | Ranked snapshots, source, time, excerpt and cue |

## Source map

| Semantic VA implementation | Standalone implementation | Isolation decision |
| --- | --- | --- |
| `src/main.py`, `src/core/ingestion.py`, `src/core/detect.py`, `src/core/crops.py` | [Worker](../apps/backend/reid_pipeline/ingest.py), [tracker](../apps/backend/reid_pipeline/tracking.py), [evidence](../apps/backend/reid_pipeline/database.py) | Keep crop revision, original file offset and source independently of the appearance worker. |
| `src/core/appearance_work.py`, `src/core/reid_work.py`, `src/core/reid_persistence.py` | [Current crop work](../apps/backend/reid_pipeline/identity_work.py), [schema](../apps/backend/reid_pipeline/schema.sql) | Replace the combined write and `track_appearance` join with `track`, `track_crop` and `identity_outcome`. |
| `src/core/reid_models.py`, `src/core/reid_routing.py` | [Shared encoder](../apps/backend/reid_pipeline/reid.py), [manifest](../tests/fixtures/dlp02/reid-manifest.json) | Use the pinned direct RGB resize contract for both flows. Height × width is 384 × 128 for people and 256 × 256 for vehicles. |
| `src/core/reid_search.py`, `src/api/routes.py` | [Search](../apps/backend/reid_pipeline/search.py), [media](../apps/backend/reid_pipeline/match_media.py), [API](../apps/backend/reid_pipeline/api.py), [page](../apps/web/app/search/page.js) | Own reference validation, cosine ranking and media access. No appearance score, Scene indexing, text or fusion. |

The [original plan](dev-loop-plan.md) records the earlier combined scope. This isolated implementation removes the Scene completion dependency for new work. Existing database columns and previously finalized receipts are left intact. An older import marked `scene_pending` retains its historical state. Its compatible successful current vectors can be searched.
