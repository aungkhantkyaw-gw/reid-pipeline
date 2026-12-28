CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;

CREATE TABLE IF NOT EXISTS recording (
    id uuid PRIMARY KEY,
    source_key text NOT NULL,
    storage_key text NOT NULL UNIQUE,
    content_identity text NOT NULL,
    recorded_start timestamptz,
    duration_sec double precision CHECK (duration_sec > 0 AND duration_sec < 'Infinity')
);

CREATE TABLE IF NOT EXISTS import_job (
    id uuid PRIMARY KEY,
    recording_id uuid NOT NULL REFERENCES recording(id),
    state text NOT NULL DEFAULT 'queued'
        CHECK (state IN ('queued', 'indexing', 'embedding', 'complete', 'incomplete', 'stopping', 'stopped')),
    pipeline_identity jsonb NOT NULL,
    claim_generation bigint NOT NULL DEFAULT 0,
    active_reid_model_identity text,
    recording_indexed boolean NOT NULL DEFAULT false,
    failure_code text,
    failure_message text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE import_job
    ADD COLUMN IF NOT EXISTS active_reid_models jsonb;

CREATE INDEX IF NOT EXISTS import_job_queue ON import_job (created_at, id) WHERE state = 'queued';

CREATE TABLE IF NOT EXISTS recording_checkpoint (
    job_id uuid PRIMARY KEY REFERENCES import_job(id),
    sequence bigint NOT NULL CHECK (sequence > 0),
    offset_sec double precision NOT NULL CHECK (offset_sec >= 0 AND offset_sec < 'Infinity'),
    state jsonb NOT NULL
);

CREATE TABLE IF NOT EXISTS clip_window (
    recording_id uuid NOT NULL REFERENCES recording(id),
    job_id uuid NOT NULL REFERENCES import_job(id),
    window_sequence bigint NOT NULL CHECK (window_sequence > 0),
    start_sec double precision NOT NULL CHECK (start_sec >= 0 AND start_sec < 'Infinity'),
    end_sec double precision NOT NULL CHECK (end_sec > start_sec AND end_sec < 'Infinity'),
    detection_metadata jsonb NOT NULL,
    PRIMARY KEY (job_id, window_sequence)
);

CREATE TABLE IF NOT EXISTS track (
    id uuid PRIMARY KEY,
    recording_id uuid NOT NULL REFERENCES recording(id),
    tracking_run_id uuid NOT NULL REFERENCES import_job(id),
    track_key bigint NOT NULL,
    object_class text NOT NULL,
    first_sec double precision NOT NULL,
    last_sec double precision NOT NULL,
    current_crop_revision integer,
    UNIQUE (tracking_run_id, track_key)
);

CREATE TABLE IF NOT EXISTS track_crop (
    track_id uuid NOT NULL REFERENCES track(id),
    revision integer NOT NULL CHECK (revision > 0),
    snapshot_key text NOT NULL,
    area_pixels integer NOT NULL CHECK (area_pixels > 0),
    media_offset_sec double precision NOT NULL CHECK (media_offset_sec >= 0 AND media_offset_sec < 'Infinity'),
    PRIMARY KEY (track_id, revision)
);

-- Existing area-only rows stay readable. Their rounded source heights
-- cannot be inferred from JPEG dimensions after coordinate truncation.
ALTER TABLE track_crop ADD COLUMN IF NOT EXISTS height_px integer CHECK (height_px > 0);
ALTER TABLE track ADD COLUMN IF NOT EXISTS details jsonb;

DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'track_current_crop' AND conrelid = 'track'::regclass) THEN
    ALTER TABLE track ADD CONSTRAINT track_current_crop
      FOREIGN KEY (id, current_crop_revision) REFERENCES track_crop(track_id, revision);
  END IF;
END $$;

CREATE TABLE IF NOT EXISTS identity_outcome (
    track_id uuid NOT NULL,
    crop_revision integer NOT NULL,
    model_identity text NOT NULL,
    model_family text NOT NULL,
    checkpoint_identity text NOT NULL,
    preprocess_version text NOT NULL,
    state text NOT NULL CHECK (state IN ('pending', 'succeeded', 'failed', 'skipped')),
    vector halfvec(2048),
    failure_code text,
    PRIMARY KEY (track_id, crop_revision, model_identity),
    FOREIGN KEY (track_id, crop_revision) REFERENCES track_crop(track_id, revision),
    CHECK ((state = 'succeeded') = (vector IS NOT NULL))
);

-- Existing content-addressed JPEGs keep their original keys and digest in the filename.
ALTER TABLE track_crop ADD COLUMN IF NOT EXISTS snapshot_sha256 text;
ALTER TABLE track_crop ADD COLUMN IF NOT EXISTS best_ts timestamptz;
ALTER TABLE recording ADD COLUMN IF NOT EXISTS capture_start timestamp;
ALTER TABLE clip_window ADD COLUMN IF NOT EXISTS wall_ts timestamptz;
ALTER TABLE clip_window ADD COLUMN IF NOT EXISTS scene_model text;
ALTER TABLE clip_window ADD COLUMN IF NOT EXISTS scene_vector halfvec;

-- Committed winners waiting for atomic publication to the run directory.
CREATE TABLE IF NOT EXISTS crop_publication (
    track_id uuid PRIMARY KEY,
    revision integer NOT NULL,
    jpeg bytea NOT NULL,
    FOREIGN KEY (track_id, revision) REFERENCES track_crop(track_id, revision)
);

CREATE TABLE IF NOT EXISTS reid_query_references (
    id uuid PRIMARY KEY,
    pixels bytea NOT NULL,
    preview bytea NOT NULL,
    candidates jsonb NOT NULL,
    embeddings jsonb NOT NULL DEFAULT '{}',
    image_hash bytea NOT NULL,
    detector_identity bytea NOT NULL,
    expires_at timestamptz NOT NULL,
    bytes bigint GENERATED ALWAYS AS (
        octet_length(pixels)::bigint + octet_length(preview)
        + octet_length(candidates::text) + octet_length(embeddings::text)
    ) STORED,
    UNIQUE(image_hash, detector_identity)
);
CREATE INDEX IF NOT EXISTS reid_reference_expiry ON reid_query_references(expires_at);

CREATE TABLE IF NOT EXISTS stream_groups (
    name text PRIMARY KEY,
    members text[] NOT NULL
);
