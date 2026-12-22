# Standalone video ReID pipeline for recorded footage

**Goal**

- **Recording index** — As a local operator, I want to index objects in recorded footage so that I can track what was indexed and which detections are searchable. `G1`
- **Identity search** — As a local operator, I want to find recorded sightings that resemble a selected object so that I can inspect matching footage at its original recording position. `G2`

**Specification**

*Local operation*

- **Independent operation** — The operator starts and uses the pipeline with its own recording library and index, with no running Semantic VA service or connection to its database. (Recording index G1, Identity search G2) `S1`
- **Local access** — The operator uses the browser and HTTP API from the same machine. Connections from another host cannot access import, search, reference or media operations. (Recording index G1, Identity search G2) `S2`
- **CUDA readiness** — If the required CUDA runtime or a configured model is unavailable, the pipeline identifies which capability is unavailable before accepting work that needs it. (Recording index G1, Identity search G2) `S3`

*Recording ingestion*

- **Recording submission** — The operator submits a finite recording with a source identifier and can supply its actual recording start time. (Recording index G1) `S4`
- **Import progress** — The operator can inspect the import state, progress through detection and indexing, and counts of pending, searchable, failed and skipped identity outcomes. (Recording index G1) `S5`
- **Sampled detections** — The pipeline processes each accepted detection sample in a finite recording. If detection cannot finish, it identifies the import as incomplete. (Recording index G1) `S6`
- **Confirmed track evidence** — A confirmed track retains its largest valid crop from the source frame and the file offset of that crop, including when the track ends before the window closes. (Recording index G1) `S7`
- **Recording time** — The pipeline preserves the file offset for playback and presents the actual recording timestamp when it can establish that timestamp. (Recording index G1, Identity search G2) `S8`

*Identity outcomes*

- **Current identity** — The pipeline makes the current crop for a person, car, truck or bus searchable after its identity outcome succeeds. Each outcome stays associated with the crop used to compute it. (Recording index G1, Identity search G2) `S9`
- **Import completion** — The pipeline reports an import complete when recording and Scene indexing finish and every supported current crop has a successful identity outcome. Unresolved work stays visible. (Recording index G1) `S10`
- **Stop and resume** — The operator can stop an import and resume unfinished work from its last durable progress point. A resume or service restart preserves current completed outcomes and creates no duplicate results for the same indexed track. (Recording index G1) `S11`
- **Retry failed crops** — The operator can requeue failed outcomes for current crops. The pipeline leaves successful outcomes and outcomes for superseded crops unchanged. (Recording index G1) `S12`

*Reference selection*

- **Reference upload** — The operator submits a single JPEG or PNG reference photo. The pipeline displays eligible detected objects and their boxes, or reports the reason the reference cannot be used. (Identity search G2) `S13`
- **Candidate selection** — The operator searches with one selected object. The browser selects the sole eligible candidate automatically and requires a choice when more than one is available. (Identity search G2) `S14`
- **Reference lifetime** — The operator can reuse a valid reference for subsequent searches without re-uploading it. When the reference expires or is evicted, the pipeline asks for the photo again. (Identity search G2) `S15`

*Search and playback*

- **ReID similarity** — The operator can rank recorded objects by similarity to the selected reference. Only playable matches with a current successful identity outcome compatible with the reference are eligible. (Identity search G2) `S16`
- **Search scope** — The operator can limit results to selected sources and a recorded-time range. Each supplied bound includes its endpoint and compares absolute recording times. A supplied bound excludes hits whose recording time is unknown. (Identity search G2) `S17`
- **ReID first** — With a Scene description and ReID-first selected, the pipeline retrieves matches by identity similarity. It reranks the positions occupied by matches that have covering-clip Scene scores. A match without a Scene score retains its original position. (Identity search G2) `S18`
- **Scene first** — With a Scene description and Scene-first selected, the pipeline selects in-scope clips by the description. Each selected clip covers at least one current compatible object occurrence within the search scope. The pipeline ranks eligible objects within those clips by identity similarity. (Identity search G2) `S19`
- **Ranking feedback** — The pipeline identifies the ranking mode used. It uses identity similarity when the Scene description is blank and reports a Scene capability failure when a nonblank combined search cannot obtain Scene scoring. (Identity search G2) `S20`
- **Playable matches** — The pipeline skips matches with unavailable media and continues beyond the initial candidate selection to fill the requested count. Scene-first can widen its ranked clip selection. The search ends when it fills the count, exhausts eligible candidates or reaches the configured search limit. (Identity search G2) `S21`
- **Match playback** — When the operator selects a result, the pipeline displays the snapshot and plays the source recording at the same object occurrence. A result whose crop revision has been superseded reports that it is unavailable. (Identity search G2) `S22`

**Acceptance Criteria**

- **Independent library** — With Semantic VA stopped, import a local test recording and retrieve a matching object through the standalone browser and HTTP API. (Independent operation S1) `A1`
- **LAN refusal** — A browser on a second machine cannot reach a reference preview from the running local installation. The operator on the installation machine can open it. (Local access S2) `A2`
- **Missing GPU** — On a host with no available CUDA GPU, submitting a new recording reports that model processing is unavailable and creates no queued import. (CUDA readiness S3, Recording submission S4) `A3`
- **Detector interruption** — If the detector fails after the third accepted sample, progress reports an incomplete import. The affected window is not reported as having zero detected objects. (Import progress S5, Sampled detections S6) `A4`
- **Retired track** — A person is confirmed within a window and leaves before that window closes. The index still contains the track's selected crop and its file offset. (Confirmed track evidence S7) `A5`
- **Recorded clock** — Import a file with a 14:00:00 recording start. An object captured 12 seconds into the file displays 14:00:12 and opens at the 12-second occurrence. (Recording time S8, Match playback S22) `A6`
- **Superseded crop** — If a track's crop changes from revision 1 at 12 seconds to revision 2 at 18 seconds during embedding, a late result for revision 1 does not become searchable for revision 2. (Current identity S9) `A7`
- **Pending completion** — A recording with four supported crops has three successful outcomes and one pending outcome. The operator sees three searchable crops and one pending crop, and the import remains incomplete. (Import progress S5, Import completion S10) `A8`
- **Restart resume** — Stop after two of five confirmed track crops have searchable outcomes and restart the service. Resume the import. The finished import has five distinct searchable tracks. (Stop and resume S11) `A9`
- **Retry selection** — Given a failed current crop and a different successful current crop, retry requeues the failure and preserves the successful result. (Retry failed crops S12) `A10`
- **Reference boxes** — A photo yielding two supported candidates and one unsupported detection shows two selectable boxes. Search waits for a candidate choice. (Reference upload S13, Candidate selection S14) `A11`
- **Expired reference** — Reusing a valid reference with a different source filter needs no upload. After expiry, using the same reference asks the operator to upload a photo again. (Reference lifetime S15) `A12`
- **Scoped similarity** — For a person reference, an eligible person hit outside the selected source and a vehicle hit inside it are excluded. Within the selected source and time range, playable person hits are ordered by identity similarity in ReID-only mode. (ReID similarity S16, Search scope S17) `A13`
- **ReID first coverage** — Five matches start in identity order A, B, C, D and E. The available Scene scores rank C, D, E and A from highest to lowest. B has no Scene score. ReID-first returns C, B, A, D and E. (ReID first S18) `A14`
- **Scene first coverage** — Given a stronger identity match outside the selected Scene clips and a high-Scene-score clip containing only an incompatible object, Scene-first excludes both. Inside selected eligible clips, matches are ordered by identity similarity. (Scene first S19) `A15`
- **Ranking fallback** — For the same reference and filters, selecting Scene-first with a blank Scene description yields the same identity ordering as ReID-only. (Ranking feedback S20) `A16`
- **Unavailable Scene** — With nonblank Scene text and Scene scoring unavailable, the request reports that Scene ranking is unavailable. A ReID-only request with the same reference remains available. (Ranking feedback S20) `A17`
- **Missing media** — In ReID-only search for two results, the three closest compatible rows have missing files and the next two are playable. Both playable matches are returned. (Playable matches S21) `A18`
- **Exact revision** — Selecting a match saved at 18 seconds shows its snapshot and an excerpt containing 18 seconds. If the result revision later changes, its old handle reports that the match is unavailable. (Match playback S22) `A19`
- **Time range boundaries** — Two eligible matches have recorded timestamps exactly at 14:00:00Z and 14:01:00Z. A third has unknown recording time. Searching from 15:00:00+01:00 through 15:01:00+01:00 includes both known-time matches and excludes the third. Clearing the time filters makes all three eligible. (Search scope S17) `A20`
- **Widen Scene shortlist** — Scene-first requests two matches. Its initial shortlisted clips yield only one playable match. A later ranked eligible clip within the search limit has another playable match. The result includes both. (Scene first S19, Playable matches S21) `A21`

**Domain Model**

```mermaid
erDiagram
    OPERATOR ||--o{ IMPORT_JOB : submits
    RECORDING ||--o{ IMPORT_JOB : processes
    RECORDING ||--o{ CLIP_WINDOW : contains
    RECORDING ||--o{ TRACK : contains
    TRACK ||--o{ TRACK_CROP : has
    TRACK_CROP ||--o{ IDENTITY_OUTCOME : produces
    OPERATOR ||--o{ REFERENCE_PHOTO : uploads
    REFERENCE_PHOTO ||--o{ REFERENCE_CANDIDATE : offers
    REFERENCE_CANDIDATE ||--o{ SEARCH_REQUEST : scopes
    SEARCH_REQUEST ||--o{ SEARCH_MATCH : returns
    TRACK_CROP ||--o{ SEARCH_MATCH : identifies
```

- **Operator** — The person using the standalone application on its own machine. (Independent operation S1, Local access S2) `D1`
- **Recording** — A finite video submitted for indexing, identified by its source and original file. A recording has an actual start time only when that time is established. (Recording submission S4, Recording time S8, Search scope S17, Match playback S22) `D2`
- **Import job** — Processing of one recording, with durable progress and a state visible to the operator. Completion requires the index and supported current identity outcomes. (Import progress S5, Sampled detections S6, Import completion S10, Stop and resume S11) `D3`
- **Clip window** — An interval in a recording that carries detection metadata and can be scored against a Scene description. (Sampled detections S6, Import completion S10, ReID first S18, Scene first S19) `D4`
- **Track** — Confirmed detections of one object within a recording and class. (Confirmed track evidence S7, Current identity S9) `D5`
- **Track crop** — A revision of the selected image of a track, tied to the source recording and an exact file offset. A track has at most one current crop. (Confirmed track evidence S7, Recording time S8, Current identity S9, Match playback S22) `D6`
- **Identity outcome** — A pending, searchable, failed or skipped result attached to one track crop and its model identity. Only a successful current compatible outcome participates in identity ranking. (Current identity S9, Import completion S10, Stop and resume S11, Retry failed crops S12, ReID similarity S16) `D7`
- **Reference photo** — A temporary uploaded photo that presents eligible object candidates while it is available. (Reference upload S13, Reference lifetime S15) `D8`
- **Reference candidate** — One eligible object and box detected in a reference photo. A search uses one candidate. (Reference upload S13, Candidate selection S14, ReID similarity S16) `D9`
- **Search request** — A selected reference candidate with its active source and time scope, requested result count and ranking mode. (Candidate selection S14, ReID similarity S16, Search scope S17, ReID first S18, Scene first S19, Ranking feedback S20, Playable matches S21) `D10`
- **Search match** — A returned identity sighting with its similarity, snapshot revision, source recording and occurrence offset. (ReID similarity S16, Playable matches S21, Match playback S22) `D11`

**Technical Design**

*Language and runtime*

- **Python and CUDA** — Run the backend and local inference in Python with PyTorch on CUDA. The browser is served by the local web application. *Why* — This carries the source model runtime and the confirmed GPU requirement into the standalone target. (Independent operation S1, CUDA readiness S3) `T1`

*Service boundaries*

- **Standalone local boundary** — The backend owns ingestion, identity inference, storage, search and media. The browser uses the local HTTP API from the same origin. *Why* — One local owner gives the UI and HTTP caller the same job, reference and match results. (Independent operation S1, Local access S2, Recording submission S4, Reference upload S13, Match playback S22) `T2`

*Frameworks and libraries*

- **Source stack** — Use FastAPI for the HTTP backend and Next.js with React for the browser UI as the source-derived v1 stack. *Why* — The stack already supports the HTTP and browser flows described by the source map. (Recording submission S4, Import progress S5, Reference upload S13, Candidate selection S14, Match playback S22) `T3`
- **Detection contract** — Use a configured object detector with class-aware tracking for finite recordings. Use the configured detector for reference images as well. *Why* — Track and query classes must have the same interpretation through indexing and reference preparation. (Sampled detections S6, Confirmed track evidence S7, Current identity S9, Reference upload S13) `T4`
- **Direct crop resize** — Use the source FastReID person and vehicle TorchScript encoders. Prepare RGB crops with direct bicubic resize to height × width 384 × 128 for people and 256 × 256 for vehicles in both ingestion and query paths. Store the model, checkpoint and preprocessing versions with the normalized 2048-dimensional vector. *Why* — Compatible ranking depends on both paths using the same model and input geometry. (Current identity S9, ReID similarity S16) `T5`
- **Scene embedding pair** — Use the source Cosmos-Embed1-448p video/text embedding pair for clip-window and Scene-description scoring. Own the Scene clip index in the standalone pipeline. *Why* — Both Scene ranking orders need compatible clip and text vectors without a Semantic VA service. (Independent operation S1, Import completion S10, ReID first S18, Scene first S19, Ranking feedback S20) `T6`

*Data*

- **Local index** — Use a project-owned PostgreSQL database with pgvector for import state, tracks, crop revisions, identity outcomes, Scene vectors and temporary references. Store recording and crop bytes in local managed storage. *Why* — Search and retry need durable model and media provenance across restarts. (Independent operation S1, Import progress S5, Current identity S9, Stop and resume S11, Reference lifetime S15, ReID similarity S16, Match playback S22) `T7`
- **Crop publication** — Publish a new crop revision only after its snapshot is durable. Store revisions at distinct paths and apply result writes to the matching current revision. Update import progress only after the work it describes is durable. *Why* — A failed write or a late result must preserve the previous valid recording, crop and identity association. (Confirmed track evidence S7, Current identity S9, Import completion S10, Stop and resume S11, Retry failed crops S12, Match playback S22) `T8`

*Interfaces to the outside*

- **Local HTTP access** — Serve browser and API on loopback by default with the browser using same-origin requests. Keep direct media resolution within configured recording and crop storage. *Why* — The first deployment is for one operator on the installation machine. (Local access S2, Match playback S22) `T9`
- **Media and clocks** — Keep file offsets separate from actual recording timestamps. Generate playback excerpts from the referenced recording and occurrence offset. *Why* — The same selected object must open at the correct position even when its recording time is unknown. (Recording time S8, Search scope S17, Match playback S22) `T10`

The design uses the drafted [data model](data-model.md).

**Out of scope**

- Letterbox preprocessing and the legacy-person embedding migration or backfill that converts existing crops to letterbox vectors.
- Importing the Semantic VA database, its embeddings or associated historical state. V1 indexes the recordings submitted to its own library.
- Live camera and RTSP capture, general Appearance search, Scene-only search, alerts and rule evaluation.
- Remote hosting, multi-user accounts, organizational permissions, and CPU-only inference for v1.

**Sources**

- The developer requested a standalone pipeline based on the source map and excluded letterbox.
- Decisions D1–D4 in the [decision tree](decision-tree.json) record the developer's choices on interface, ranking, access and hardware.
- The [pinned source map](../../maps/map-20261221T145419-0ed724/plan-map.json) supplies the existing ingestion, embedding, recovery and search contracts.
- The [sources record](sources.md) identifies the pre-letterbox model contract, Scene dependencies, review observations and proposals used in this draft.
