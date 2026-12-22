# Standalone ReID pipeline sources

## Developer direction

- The developer asked to initialize `reid-pipeline` as a Git repository and start a dev-loop specification for standalone Object Detection, ReID embedding and ReID Search using the `semantic-va` source map.
- The developer excluded letterbox. Treat letterbox preprocessing and its dedicated legacy-person-vector migration and backfill as outside the standalone scope.

## Source evidence

- The [source map](../../maps/map-20261221T145419-0ed724/plan-map.json) describes `semantic-va/main` at `d7606aad49c17caa7f04d28ae23b1abb3d880dfe`. Its ingest workflow indexes finite recordings and saves confirmed-track crops from full-resolution frames. Its embedding workflow produces current, versioned person and vehicle outcomes. Its search workflow selects an uploaded reference object and returns scoped matches with media provenance.
- The source routes `person` to the person encoder and `car`, `truck`, and `bus` to the vehicle encoder. It uses the same crop transform and model identity in ingestion and reference search. [Routing](D:/GalaxyWaveRemote/semantic-va/src/core/reid_routing.py:17) · [Reference embedding](D:/GalaxyWaveRemote/semantic-va/src/core/reid_search.py:325)
- The pre-letterbox revision `37540f2dda4300a0705eb4ebc046269f5b24bb04` used direct bicubic RGB resizing to height × width 384 × 128 for people and 256 × 256 for vehicles. Commit `83db76c` changed the person preprocessing version and kept the same model artifact and checkpoint identities. This supplies a source-supported direct-resize baseline for both ingestion and query embeddings. [Current manifest](D:/GalaxyWaveRemote/semantic-va/models/reid/manifest.json)
- The source has a pending-work recovery path and a distinct letterbox migration. Only the former supplies the standalone recovery baseline. [Recovery worker](D:/GalaxyWaveRemote/semantic-va/src/core/reid_work.py:299)
- The [preceding review](D:/GalaxyWaveRemote/semantic-va/.dev-loop/maps/map-20261221T142217-eb3ec8/review.md) supplies observed failure cases for spec acceptance: track expiry before crop persistence, revision-to-file consistency, permissions when shared, and playable hits beyond unavailable media. The legacy letterbox backfill finding applies to the excluded workflow.

## Target and interpretation

- New product scope. `reid-pipeline` holds the source-derived plan and has an initialized local `main` branch with no commits or product implementation at the start of specification.
- Standalone means the pipeline can ingest, store and search its own data without a running `semantic-va` app or its database. The recording baseline is finite files and newly indexed data, following the mapped workflow. Existing data migration, live camera ingestion and general appearance search are outside this initial baseline.
- The first decision round covers the operator interface, ranking scope, deployment audience and hardware requirement. Recommendations are proposals. The decision tree records confirmed answers once received.
- The dev-loop specification workflow uses deep mode because the feature spans recording ingestion, durable identity outcomes and a separate search flow.

## Confirmed first-round decisions

- D1. The developer selected HTTP API + browser UI.
- D2. The developer answered “1 + 2.” The draft includes ReID similarity with source and time filters and optional Scene text with ReID-first and Scene-first ranking. Scene-only search was not selected.
- D3. The developer selected local-only operation for one operator.
- D4. The developer selected CUDA GPU as required hardware.
- The developer closed the decision round with “Finish — ဒီ scope နဲ့ spec draft ရေးပါ”. This authorizes drafting.

## Additional source observations and design basis

- The source uses separate compatible video-clip and text embeddings for Scene scoring. Its configured model is Cosmos-Embed1-448p. The Scene-first path retrieves eligible clips before ordering object matches. The ReID-first path obtains object matches before applying available Scene scores. [Scene configuration](D:/GalaxyWaveRemote/semantic-va/config.yaml:80) · [Ranking](D:/GalaxyWaveRemote/semantic-va/src/core/reid_search.py:422) · [Scene reranking](D:/GalaxyWaveRemote/semantic-va/src/core/reid_search.py:513)
- The source presents reference objects with bounding boxes, permits repeated searches for a live reference, and scopes and plays each returned object using its recording position. [Reference and media routes](D:/GalaxyWaveRemote/semantic-va/src/api/routes.py:213)
- The draft retains the source implementation baseline for Python, FastAPI, Next.js, PostgreSQL/pgvector, local storage and Cosmos clip/text scoring, with local-only HTTP exposure and an independent index. These are technical design proposals to review with the draft. Artifact locations, throughput targets and operating sizes are left to the build.
- Proposed corrections carry the previously reviewed durability and search failure cases into acceptance criteria. The draft expects independent media provenance, no result relabeling after crop replacement, and continued search past unavailable media within the selected ranking scope.

## Independent review evidence

- Round 1 was completed by the specification reviewer `/root/standalone_spec_review` using relayed draft and source evidence. The direct file reader could not start under the Windows sandbox. The [round 1 verdict](spec-review.r1.json) records three issues resolved from source behavior.
- ReID-first preserves the position of each hit without a Scene score and reranks only the scored positions. [Source rank fusion](D:/GalaxyWaveRemote/semantic-va/src/core/search.py:2994)
- Scene-first limits clip eligibility to clips covering compatible objects in scope, then widens the initial shortlist when unavailable media leave too few playable hits. [Source Scene shortlist](D:/GalaxyWaveRemote/semantic-va/src/core/reid_search.py:470) · [Source clip scope](D:/GalaxyWaveRemote/semantic-va/src/core/reid_search.py:487)
- Recorded time comparisons include both supplied endpoints after converting to absolute time. Bounded queries exclude missing timestamps. [Source time filter](D:/GalaxyWaveRemote/semantic-va/src/core/search.py:3025)
- The same reviewer rechecked the changed statements in [round 2](spec-review.r2.json) and [round 3](spec-review.r3.json). The ReID-first acceptance example now proves both a changed order and the unchanged position of the unscored match. The final round has no open findings.
