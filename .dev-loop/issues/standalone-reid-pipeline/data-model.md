# Standalone ReID data model

Follows Local index T7, Crop publication T8, and Media and clocks T10 in [the draft specification](specification.md).

```mermaid
erDiagram
    recording ||--o{ import_job : processed_by
    recording ||--o{ clip_window : spans
    recording ||--o{ track : contains
    track ||--o{ track_crop : selects
    track_crop ||--o{ identity_outcome : embeds
    reference_photo ||--o{ reference_candidate : offers
    reference_candidate ||--o{ reference_vector : embeds
```

| Record | Key and essential fields | Domain and rules |
| --- | --- | --- |
| `recording` | `id UUID PK`, `source_key text`, `storage_key text`, `content_identity text`, `recorded_start timestamptz nullable`, `duration_sec double` | Recording D2. Media resolves through managed storage. Actual recorded time stays absent when unknown. Recording submission S4, Recording time S8, Local index T7. |
| `import_job` | `id UUID PK`, `recording_id UUID FK`, `state enum`, `committed_position_sec double nullable`, `failure_code text nullable`, timestamps | Import job D3. Index receipts describe durable work. Counts can be derived from current outcomes. Stop and resume S11, Crop publication T8. |
| `clip_window` | `id UUID PK`, `recording_id UUID FK`, `start_sec double`, `end_sec double`, `detection_metadata jsonb`, `scene_model_version text nullable`, `scene_vector vector nullable` | Clip window D4. Windows hold file-relative bounds and their own Scene model identity. ReID first S18, Scene first S19, Scene embedding pair T6. |
| `track` | `id UUID PK`, `recording_id UUID FK`, `tracking_run_id UUID`, `track_key bigint`, `object_class text`, `first_sec double`, `last_sec double`, `current_crop_revision integer nullable` | Track D5. Unique tracking-run and track key. Current crop must reference this track. Confirmed track evidence S7, Crop publication T8. |
| `track_crop` | `track_id UUID FK`, `revision integer`, composite PK, `snapshot_key text`, `area_pixels integer`, `media_offset_sec double` | Track crop D6. Immutable crop bytes and offset for each revision. A current pointer changes only after durable publication. Current identity S9, Match playback S22, Crop publication T8. |
| `identity_outcome` | `track_id UUID`, `crop_revision integer`, `model_identity text`, composite PK and crop FK, `model_family text`, `checkpoint_identity text`, `preprocess_version text`, `state enum`, `vector halfvec(2048) nullable`, `failure_code text nullable` | Identity outcome D7. A usable vector belongs to a successful outcome and current compatible revision. Retry changes the existing failed outcome. Retry failed crops S12, ReID similarity S16, Direct crop resize T5. |
| `reference_photo` | `id UUID PK`, `image_bytes bytea`, `preview_bytes bytea`, `expires_at timestamptz`, optional image and detector reuse keys | Reference photo D8. Holds expiring normalized pixels and preview. Reference lifetime S15, Local index T7. |
| `reference_candidate` | `reference_id UUID FK`, `candidate_id integer`, composite PK, `object_class text`, `normalized_box` | Reference candidate D9. The box belongs to the given photo. The candidate key is scoped to the reference. Reference upload S13, Candidate selection S14. |
| `reference_vector` | `reference_id UUID`, `candidate_id integer`, `model_identity text`, composite PK and candidate FK, `vector vector(2048)` | Cached identity vector for a Reference candidate D9. Eligibility follows the reference lifetime and compatible model identity. Reference lifetime S15, ReID similarity S16, Direct crop resize T5. |

Operator D1 is the local caller. V1 uses no operator account table. Search request D10 and Search match D11 are transient API data. A match carries a reference to the recording and the exact track crop revision, the occurrence offset and the score. The media endpoint rechecks that provenance when opening a match.
