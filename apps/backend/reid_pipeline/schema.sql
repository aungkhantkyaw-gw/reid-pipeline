-- Semantic VA recorded-file and ReID tables. One standalone import owns one run.
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;

CREATE TABLE IF NOT EXISTS stream_runs (
    run_id      UUID NOT NULL,
    stream_id   TEXT NOT NULL,
    url         TEXT NOT NULL,
    is_file     BOOLEAN NOT NULL,
    fps         DOUBLE PRECISION,
    width       INTEGER,
    height      INTEGER,
    started_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, stream_id),
    UNIQUE (run_id),
    recording_id uuid NOT NULL,
    content_identity text NOT NULL,
    recorded_start timestamptz,
    capture_start timestamp,
    duration_sec double precision CHECK (duration_sec > 0 AND duration_sec < 'Infinity')
);

CREATE TABLE IF NOT EXISTS recording_imports (
    source_id text PRIMARY KEY,
    pipeline_key text NOT NULL,
    completed boolean NOT NULL DEFAULT false,
    completed_at timestamptz,
    checkpoint_seq bigint NOT NULL DEFAULT 0,
    checkpoint_end double precision,
    resume_state jsonb,
    seek_disabled boolean NOT NULL DEFAULT false,
    -- Queue and worker claim are local to this service.
    id uuid UNIQUE NOT NULL REFERENCES stream_runs(run_id),
    state text NOT NULL DEFAULT 'queued'
        CHECK (state IN ('queued', 'indexing', 'embedding', 'complete', 'incomplete', 'stopping', 'stopped')),
    claim_generation bigint NOT NULL DEFAULT 0,
    active_reid_models jsonb,
    failure_code text,
    failure_message text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS recording_import_queue ON recording_imports (created_at, id) WHERE state = 'queued';

CREATE TABLE IF NOT EXISTS recording_times (
    source_id TEXT PRIMARY KEY,
    start_utc TIMESTAMPTZ NOT NULL,
    end_utc TIMESTAMPTZ NOT NULL CHECK (end_utc > start_utc),
    provenance TEXT NOT NULL,
    frame_clock BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS indexed_files (
    path        TEXT        PRIMARY KEY,
    bytes       BIGINT      NOT NULL,
    mtime       DOUBLE PRECISION NOT NULL,
    stream_id   TEXT        NOT NULL,
    run_id      UUID,
    status      TEXT        NOT NULL DEFAULT 'pending',
    error       TEXT,
    windows     INT         NOT NULL DEFAULT 0,
    rows_written INT        NOT NULL DEFAULT 0,
    seconds     DOUBLE PRECISION,
    took_ms     INT,
    indexed_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Preserve clip timing for short tails and imports without a Cosmos encoder.
CREATE TABLE IF NOT EXISTS clip_vectors (
    id          BIGSERIAL PRIMARY KEY,
    run_id      UUID        NOT NULL,
    stream_id   TEXT        NOT NULL,
    wall_ts     TIMESTAMPTZ NOT NULL,
    stream_ts   DOUBLE PRECISION NOT NULL,
    clip_start  DOUBLE PRECISION NOT NULL,
    clip_end    DOUBLE PRECISION NOT NULL,
    embedding   vector(768),
    evidence_id UUID,
    media_ts    DOUBLE PRECISION,
    model_id text,
    capture_ts timestamp,
    recorded_at timestamptz,
    window_sequence bigint NOT NULL,
    UNIQUE (run_id, window_sequence),
    FOREIGN KEY (run_id, stream_id) REFERENCES stream_runs(run_id, stream_id),
    CHECK (clip_start >= 0 AND clip_end > clip_start AND clip_end < 'Infinity')
);
CREATE INDEX IF NOT EXISTS clip_vectors_stream ON clip_vectors (stream_id, wall_ts DESC);
CREATE INDEX IF NOT EXISTS clip_vectors_run_time ON clip_vectors (run_id, media_ts);

CREATE TABLE IF NOT EXISTS clip_cv (
    clip_id    BIGINT PRIMARY KEY,
    run_id     UUID NOT NULL,
    stream_id  TEXT NOT NULL,
    wall_ts    TIMESTAMPTZ NOT NULL,
    counts     JSONB NOT NULL,
    classes    TEXT[] NOT NULL,
    zones      JSONB,
    track_ids  BIGINT[],
    model_id   TEXT NOT NULL,
    detect_fps REAL NOT NULL,
    detection_metadata jsonb NOT NULL,
    FOREIGN KEY (clip_id) REFERENCES clip_vectors(id)
);

CREATE TABLE IF NOT EXISTS tracks (
    id            BIGSERIAL PRIMARY KEY,
    run_id        UUID NOT NULL,
    track_key     BIGINT NOT NULL,
    stream_id     TEXT NOT NULL,
    class         TEXT NOT NULL,
    first_ts      TIMESTAMPTZ NOT NULL,
    last_ts       TIMESTAMPTZ NOT NULL,
    frames        INTEGER NOT NULL,
    dwell_seconds DOUBLE PRECISION GENERATED ALWAYS AS
                  (EXTRACT(EPOCH FROM (last_ts - first_ts))) STORED,
    zones         TEXT[],
    path          JSONB,
    model_id      TEXT NOT NULL,
    first_pts double precision,
    last_pts double precision,
    recorded_start timestamptz,
    recorded_end timestamptz,
    UNIQUE(run_id, track_key),
    FOREIGN KEY (run_id, stream_id) REFERENCES stream_runs(run_id, stream_id)
);
CREATE INDEX IF NOT EXISTS tracks_stream ON tracks (stream_id, last_ts DESC);

CREATE TABLE IF NOT EXISTS detections (
    id        BIGSERIAL PRIMARY KEY,
    run_id    UUID NOT NULL,
    stream_id TEXT NOT NULL,
    wall_ts   TIMESTAMPTZ NOT NULL,
    frame_ts  DOUBLE PRECISION NOT NULL,
    track_key BIGINT,
    class     TEXT NOT NULL,
    score     REAL NOT NULL,
    bbox      REAL[] NOT NULL,
    model_id  TEXT NOT NULL,
    recorded_at timestamptz
);

-- Shared crop metadata only. There is no appearance encoder or appearance vector.
CREATE TABLE IF NOT EXISTS track_appearance (
    run_id uuid NOT NULL,
    track_key bigint NOT NULL,
    stream_id text NOT NULL,
    class text NOT NULL,
    best_ts timestamptz NOT NULL,
    crop_px integer NOT NULL,
    crop_path text NOT NULL,
    media_ts double precision CHECK (media_ts >= 0 AND media_ts < 'Infinity'),
    recorded_at timestamptz,
    crop_revision integer NOT NULL DEFAULT 1,
    area_pixels integer,
    snapshot_sha256 text,
    PRIMARY KEY (run_id, track_key),
    FOREIGN KEY (run_id, track_key) REFERENCES tracks(run_id, track_key) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS track_appearance_class ON track_appearance (run_id, stream_id, class);

CREATE TABLE IF NOT EXISTS track_reid (
    run_id UUID NOT NULL,
    track_key BIGINT NOT NULL,
    crop_path TEXT NOT NULL,
    crop_px INT NOT NULL,
    reid_kind TEXT NULL CHECK (reid_kind IN ('person', 'vehicle')),
    embedding halfvec(2048) NULL,
    model_id TEXT NULL,
    checkpoint_sha256 TEXT NULL,
    preprocess_version TEXT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'succeeded', 'failed', 'skipped')),
    error_code TEXT NULL,
    error_detail TEXT NULL,
    embedded_at TIMESTAMPTZ NULL,
    PRIMARY KEY (run_id, track_key),
    FOREIGN KEY (run_id, track_key)
        REFERENCES track_appearance (run_id, track_key) ON DELETE CASCADE,
    CHECK (
        (status = 'succeeded' AND embedding IS NOT NULL AND reid_kind IS NOT NULL
         AND model_id IS NOT NULL AND checkpoint_sha256 IS NOT NULL
         AND preprocess_version IS NOT NULL)
        OR (status <> 'succeeded' AND embedding IS NULL)
    ),
    crop_revision integer NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS track_reid_pending ON track_reid (run_id) WHERE status = 'pending';

-- Local journal of JPEG writes that have committed but not reached disk.
CREATE TABLE IF NOT EXISTS crop_publication (
    run_id uuid NOT NULL,
    track_key bigint NOT NULL,
    crop_revision integer NOT NULL,
    jpeg bytea NOT NULL,
    PRIMARY KEY (run_id, track_key),
    FOREIGN KEY (run_id, track_key) REFERENCES track_appearance(run_id, track_key) ON DELETE CASCADE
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

-- Named search scopes. A stream may belong to several groups, including before indexing.
CREATE TABLE IF NOT EXISTS stream_groups (
    id UUID PRIMARY KEY,
    name TEXT COLLATE "C" NOT NULL UNIQUE CHECK (btrim(name) <> ''),
    version BIGINT NOT NULL DEFAULT 1 CHECK (version > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS stream_group_streams (
    group_id UUID NOT NULL REFERENCES stream_groups(id) ON DELETE CASCADE,
    stream_id TEXT COLLATE "C" NOT NULL CHECK (btrim(stream_id) <> ''),
    PRIMARY KEY (group_id, stream_id)
);
