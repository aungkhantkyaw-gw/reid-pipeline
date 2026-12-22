# Standalone video ReID implementation plan

**Revision 1 · confirmed**

[Approved specification](../.dev-loop/issues/standalone-reid-pipeline/specification.md) · [Approved data model](../.dev-loop/issues/standalone-reid-pipeline/data-model.md) · [Interactive plan data](../.dev-loop/plans/standalone-reid-pipeline/plan-preview.json) · [Design decisions](../.dev-loop/plans/standalone-reid-pipeline/decision-tree.json) · [Source map](../.dev-loop/maps/map-20261221T145419-0ed724/plan-map.json)

## Scope and deployment

The v1 installation runs on a single local CUDA workstation. A loopback Next.js application provides the operator UI and proxies the local API under the browser origin. A loopback FastAPI process owns one bounded GPU worker, durable job orchestration, both indexes, search and media. This release uses one backend process with one CUDA scheduler. PostgreSQL with pgvector and the recording/crop filesystem belong to the installation. Models and native drivers are provisioned locally. Tracks and query embedding stay within the installation. Spec links: S1–S3, A1–A3.

| Concern | Selected design |
| --- | --- |
| Work admission | Check the dependencies for each capability at startup and when admitting dependent work. Startup can report ReID and Scene readiness independently. Reject a new import requiring unavailable processing before inserting its job. Use bounded work admission and a single CUDA executor across detector, ReID and Cosmos operations. Yield between units of work so short reference queries can take a turn during imports. |
| HTTP and browser | FastAPI is the sole owner of input and state rules. Next.js calls it through a fixed local origin. Bind both listeners to loopback. Validate loopback Host and permitted browser origin on local mutating routes and keep CORS closed to other origins. The browser does not receive filesystem keys. |
| Model identity | Load configured local artifacts under an explicit manifest with class mapping, version, artifact and checkpoint identity, input geometry and output dimensions. Direct bicubic RGB crops are **384 × 128 (height × width) for people** and **256 × 256 for vehicles**. Person uses the Market1501 source model. Car, truck and bus use the VeRi source model. Keep corpus and query preprocessing identical and normalize valid 2048-dimensional output once. Cosmos-Embed1-448p supplies compatible video/text embeddings. |
| Media decode | Follow the source method. PyAV/FFmpeg opens and demuxes the finite recording. PyNvVideoCodec/NVDEC decodes display-order frames on CUDA and the adapter transfers tensor ownership safely across model work. Preserve original frame PTS relative to the recording origin. Bound frames and batches and backpressure finite input until accepted samples complete. |
| Work recovery | Persist the contiguous clip boundary with versioned sampler, tracker, sequence allocator and overlap-frame descriptors. Seek to a verified earlier anchor to reconstruct overlap, then resume at the next accepted sample. When seeking is unreliable, decode from the beginning until the saved boundary can be aligned and restore its committed state. |
| Storage | Use a dedicated PostgreSQL schema and local recording/crop roots. Store relative media keys, match provenance and vector model identity. The identity context writes versioned crop and outcome records through its owner interface. PostgreSQL coordinates consistent updates with publication of durable file bytes. |

The API is independently versioned for this project. The Semantic VA map establishes source behavior and implementation reference points. Its provisional IDs, database and migration history stay outside the target contract.

## Execution flows

### Recording import and completion

1. The browser submits one finite recording, source key and optional actual recording start. Validate fields and paths at the backend and probe the actual container/video stream through the local media adapter. Stage the bytes, derive content identity and publish under a managed key before creating the recording and queued job in PostgreSQL.
2. The runtime claims a job under a monotonically fenced attempt. Lock out a second active runtime owner using the project database. The recording context owns the job, recording, clip windows, checkpoint and Scene receipt. Unavailable capability, unsupported media and persistence failure have distinct responses.
3. Decode accepted samples in file order. A seek or container timestamp does not replace media position. Keep frame ownership until all consumers finish. Update the tracker with the configured detection class and confidence contract. Retain confirmed tracks and their best full-frame RGB crops until each owner write is durable, including retired tracks and the EOF drain.
4. Stage a larger snapshot at a new immutable revision key and make it durable. In a transaction, the identity owner writes track/crop rows and publishes the current pointer. The recording owner writes the clip aggregate and advances only the contiguous checkpoint for that same committed work. A failed attempt leaves the previous pointer and receipt authoritative. Unreferenced staged assets are eligible for cleanup only after publication has definitely been abandoned.
5. The indexed recording receipt makes independent Scene-window and object-crop work eligible. Scene writes versioned clip vectors in the recording context. ReID picks current crop revisions, obtains per-crop results from the shared inference action and stores them conditionally through the identity owner. The finalizer reads both owned receipts and current outcomes before marking the import complete. A missing current outcome is reported as pending. Unsupported detection classes can contribute to detection metadata and skipped counts but have no searchable identity vector.

### Stop, resume and retry

- **Job states** — `queued` → `indexing` → `embedding` → `complete`. Include `stopping`, `stopped` and `incomplete` as observable states. An error identifies its stage. Unfinished Scene or supported-object work prevents completion. Stage detail identifies required Scene and ReID work within `embedding`.
- **Stop** records a durable stop request and signals the active claim. Stop checks run before admission of new frame/model units, before each persistence transaction and after an already-running GPU unit returns. Respect the last committed checkpoint.
- **Resume** creates a new claim generation for the existing job and retains its recording, tracking run ID and durable clip and crop keys. Validate file hash, model/sampling identity and checkpoint format. Restore association state, next-object allocator and sample cursor. Recover overlap frames by replay where needed and verify the boundary before new writes. If replay cannot establish the same boundary, expose incomplete state for that job.
- **Automatic recovery** runs after acquisition of the runtime owner lock. Reconcile only interrupted attempts. An operator-stopped job stays stopped. A released attempt cannot later update rows under an old generation. A restart with a completed recording receipt resumes missing Scene/crop work without reimporting committed windows.
- **Retry** moves failed outcomes matching the current crop and model back to pending. A retry cannot overwrite a successful outcome or attach to a replaced crop. Repeated commands converge on the same durable work rather than duplicating attempts or search rows.

### Reference and ranking

1. The operator uploads a single JPEG/PNG. The backend validates format, byte and pixel limits, and normalizes orientation/RGB. Detect supported class candidates, clamp boxes, and reject invalid or empty crops. Store the preview, oriented source pixels and scoped candidate IDs in a bounded expiring cache. A compatible live reference may be reused. The browser auto-selects a sole candidate and otherwise requires a selection. Report no eligible object and expired/evicted reference separately.
2. Validate an active reference and its selected candidate. Reuse its vector only for the same model/checkpoint/direct-resize identity. Scope by source and inclusive recorded-time bounds before ranking. Reject reversed bounds. Compare absolute instants and exclude unknown recording times only when a recorded bound is supplied. Preserve unknown values and file offsets in unbounded results.
3. **Similarity** returns compatible current object outcomes in cosine order with deterministic tie-breaks. A blank/whitespace-only Scene description uses this same path and reports the effective mode. Check media and continue beyond the first batch until the requested count, available candidates or configured limit is reached.
4. **ReID-first** retrieves object candidates in identity order. For each match, select the covering clip in the original recording nearest its center, with a stable clip-key tie-break. Use source-style reciprocal rank fusion with \(k = 60\) to permute only scored positions. Preserve unmatched positions exactly. Use the test fixture C, B, A, D, E for S18/A14.
5. **Scene-first** retrieves scoped Scene clips covering at least one current compatible object occurrence inside the requested scope. Rank those clips by Scene similarity and their eligible object matches by identity distance. Expand the clip shortlist and candidate page if unavailable media prevent filling the requested result count. Stop on exhaustion or the configured search limit.
6. If a nonblank Scene-assisted request needs an unavailable scorer, return a clear capability error. The ReID-only entry path remains available when its own dependencies are ready. An individual unscored covering clip is handled under the chosen ranking rules.
7. A match handle contains opaque recording/track/crop/model provenance. Resolve it to the exact current crop and recording before opening media. Return a JPEG and an excerpt from the matched recording, with cue position relative to the excerpt. Reject stale results and out-of-root storage keys. The UI displays the original recorded time where available and cues the selected occurrence rather than the excerpt's start.

## External design

**Import page** — recording file, source key and optional actual recording start → accepted job → durable status and per-crop counts. The operator can stop, resume or retry where the state permits. Failure reasons and capability readiness are visible in the import view.

**Search page** — reference photo and candidate boxes → source, time and ranking selection → results with effective mode, score, recorded time or unknown, and snapshot. Selecting a result opens that result's excerpt. An expired reference offers upload again; changed or missing media prompts a fresh search. The API provides the same observable transitions without requiring the browser.

| Route | Contract |
| --- | --- |
| `GET /v1/capabilities` | Returns independent import, ReID, Scene and media readiness with stable optional reasons. |
| `POST /v1/imports` | Multipart `file`, `source_key`, optional `recorded_start`. Durable acceptance returns HTTP 202 with `recording_id`, `job_id`, `state`. |
| `GET /v1/imports` and `GET /v1/imports/{job_id}` | List or read job receipt, state, durable progress offset, current counts and any failure. |
| `POST /v1/imports/{job_id}/commands` | JSON `command` of `stop`, `resume` or `retry_failed`. Returns the durable result of the accepted command; refuses an invalid transition with a state conflict. |
| `POST /v1/references` | Multipart `photo`. Returns `reference_id`, `candidates[id,class,box]`, `expires_at`, preview URL, or a no-object result. An expired reference is unavailable. |
| `GET /v1/references/{id}/preview` | Temporary JPEG preview for the exact live reference. |
| `POST /v1/search` | JSON reference/candidate IDs, optional source keys and inclusive recorded-time bounds, result count, ranking mode and Scene text. Omitted source scope means all eligible sources. An explicit empty scope means no sources. Returns effective ranking and ordered match metadata/media handles. |
| `GET /v1/matches/{id}/snapshot` and `GET /v1/matches/{id}/excerpt` | Original JPEG snapshot or MP4 excerpt. The result includes same-source offset/cue metadata; invalid, expired or replaced media is reported as unavailable. |

Use machine-readable errors with a brief operator-facing message. Distinguish validation, unknown jobs, state conflicts, expired references or stale match handles, unavailable capabilities and busy worker admissions. Store only appropriate local media metadata in error responses.

## Delivery order and verification

| Slice | Delivered outcome | Build dependency and verification |
| --- | --- | --- |
| **DLP-01** | Submit a local recording and produce durable detection windows and crop evidence | First. Real NVDEC file timing, detector adapter, API and media storage, failed-window receipts, local-only boundary, retired-track retention. |
| **DLP-02** | Create durable current identity outcomes and truthful completion | DLP-01 provides checkpoint and crop identities. Both model families, legacy direct resize compatibility, stale outcome rejection, pending counts. Completion can use a controlled Scene receipt until DLP-05. |
| **DLP-03** | Stop, resume and retry an existing job | DLP-01 and DLP-02 provide persisted receipts and conditional outcomes. Real storage restart/replay, claim fencing and failed current-crop retry. |
| **DLP-04** | Search from the browser or API and play a ReID-only match | DLP-02 provides compatible current vectors. Photo upload/expiry, boxes, inclusive filters, missing-media expansion, exact recording playback. |
| **DLP-05** | Enable both Scene-assisted orders and verify the standalone product | DLP-01 provides indexed windows and DLP-04 provides the object query and media path. Real paired model clip/text scoring, unscored rank preservation, Scene shortlist widening, independent browser and HTTP acceptance. |

The [plan report](../.dev-loop/plans/standalone-reid-pipeline/plan-preview.json) attaches planned cases to their workflow actions and pathways, covers all 21 approved acceptance criteria and keeps deployment E2E checks separate from unit and boundary tests. Each delivery slice lists its gates in that report. All tests are planned. The release requires all five slices and both public-entry E2E journeys. Project gate commands, compatible dependency pins and fixture locations are established during implementation from the verified CUDA, codec and database environment.

## Exclusions

Letterbox preprocessing and its backfill are excluded. The standalone database starts with newly submitted recordings. Scope excludes copying Semantic VA data, live capture, Scene-only or general Appearance search, rules/alerts, non-local hosting and CPU inference.
