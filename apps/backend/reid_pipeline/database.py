from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
import logging
from uuid import UUID

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .capture_time import file_span
from .checkpoint import occurrence_time
from .migration import install_schema
from .reid import CLASS_FAMILIES
from .tracking import Track


log = logging.getLogger(__name__)


class ClaimLost(RuntimeError):
    pass


@dataclass(frozen=True)
class RawDetection:
    wall_ts: datetime
    frame_ts: float
    track_key: int | None
    label: str
    score: float
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class Window:
    sequence: int
    start: float
    end: float
    metadata: dict
    scene_model: str | None = None
    scene_vector: list[float] | None = None
    raw_detections: tuple[RawDetection, ...] = ()


class EvidenceStore:
    """Publish a single current crop and ReID result per (run_id, track_key)."""

    def publish(self, connection, job: dict, tracks: list[Track]) -> None:
        for track in tracks:
            details = track.details
            connection.execute(
                """INSERT INTO tracks (run_id, track_key, stream_id, class, first_ts, last_ts,
                                      frames, zones, path, model_id, first_pts, last_pts, recorded_start, recorded_end)
                   SELECT run_id, %s, stream_id, %s, coalesce(to_timestamp(%s), started_at),
                          coalesce(to_timestamp(%s), started_at), %s, %s, %s, %s, %s, %s,
                          recorded_start + %s * interval '1 second', recorded_start + %s * interval '1 second'
                   FROM stream_runs WHERE run_id = %s
                   ON CONFLICT (run_id, track_key) DO UPDATE SET
                       last_ts = excluded.last_ts, frames = excluded.frames, zones = excluded.zones,
                       path = excluded.path, last_pts = excluded.last_pts, recorded_end = excluded.recorded_end""",
                (track.key, track.label, details.get("first_wall"), details.get("last_wall"),
                 details.get("hits", 1), details.get("zones", []), Jsonb(details.get("path", [])),
                 job.get("pipeline_identity", {}).get("detector", {}).get("artifact", "unknown"),
                 track.first_sec, track.last_sec, track.first_sec, track.last_sec, job["id"]),
            )
            if track.best is not None:
                self._publish_crop(connection, job["id"], track)

    @staticmethod
    def _publish_crop(connection, run, track):
        crop = track.best
        if not crop.key:
            raise ValueError("Cannot publish a crop that has no durable media key.")
        kind = CLASS_FAMILIES.get(track.label)
        row = connection.execute(
            """WITH winner AS (
                 INSERT INTO track_appearance (run_id, track_key, stream_id, class, best_ts, crop_px,
                                               crop_path, media_ts, recorded_at, area_pixels, snapshot_sha256)
                 SELECT run_id, %s, stream_id, %s, coalesce(to_timestamp(%s), now()), %s, %s, %s,
                        recorded_start + %s * interval '1 second', %s, %s FROM stream_runs WHERE run_id=%s
                 ON CONFLICT (run_id, track_key) DO UPDATE SET
                    crop_px=excluded.crop_px, crop_path=excluded.crop_path, best_ts=excluded.best_ts,
                    media_ts=excluded.media_ts, recorded_at=excluded.recorded_at,
                    area_pixels=excluded.area_pixels, snapshot_sha256=excluded.snapshot_sha256,
                    crop_revision=track_appearance.crop_revision+1
                 WHERE excluded.crop_px > track_appearance.crop_px
                 RETURNING run_id, track_key, crop_path, crop_px, crop_revision
               )
               INSERT INTO track_reid (run_id, track_key, crop_path, crop_px, crop_revision, reid_kind, status, error_code)
               SELECT run_id, track_key, crop_path, crop_px, crop_revision, %s, %s, %s FROM winner
               ON CONFLICT (run_id, track_key) DO UPDATE SET
                   crop_path=excluded.crop_path, crop_px=excluded.crop_px, crop_revision=excluded.crop_revision,
                   reid_kind=excluded.reid_kind, status=excluded.status, error_code=excluded.error_code,
                   error_detail=NULL, embedding=NULL, model_id=NULL, checkpoint_sha256=NULL,
                   preprocess_version=NULL, embedded_at=NULL
               RETURNING crop_revision""",
            (track.key, track.label, track.details.get("last_wall"), crop.height_px, crop.key,
             crop.offset_sec, crop.offset_sec, crop.area_pixels,
             sha256(crop.jpeg).hexdigest() if crop.jpeg is not None else None, run,
             kind, "pending" if kind else "skipped", None if kind else "unsupported_class"),
        ).fetchone()
        if row and crop.jpeg is not None:
            connection.execute(
                """INSERT INTO crop_publication (run_id, track_key, crop_revision, jpeg) VALUES (%s, %s, %s, %s)
                   ON CONFLICT (run_id, track_key) DO UPDATE
                   SET crop_revision=excluded.crop_revision, jpeg=excluded.jpeg""",
                (run, track.key, row["crop_revision"], crop.jpeg),
            )

    @staticmethod
    def flush_crops(connection, media):
        while True:
            with connection.transaction():
                rows = connection.execute(
                    """SELECT p.*, a.crop_revision AS current_revision, a.snapshot_sha256
                       FROM crop_publication p JOIN track_appearance a USING (run_id, track_key)
                       ORDER BY run_id, track_key LIMIT 32 FOR UPDATE OF p, a"""
                ).fetchall()
                for row in rows:
                    if row["crop_revision"] == row["current_revision"]:
                        if sha256(row["jpeg"]).hexdigest() != row["snapshot_sha256"]:
                            raise OSError("Invalid staged crop.")
                        media.publish_crop(row["run_id"], row["track_key"], row["jpeg"])
                    connection.execute("DELETE FROM crop_publication WHERE run_id=%s AND track_key=%s",
                                       (row["run_id"], row["track_key"]))
                if len(rows) < 32:
                    return

    @staticmethod
    def pending(connection, job_id, limit):
        return connection.execute(
            """SELECT a.track_key, a.class AS object_class, a.crop_revision AS revision,
                      a.crop_path AS snapshot_key, a.snapshot_sha256
               FROM track_reid r JOIN track_appearance a USING (run_id, track_key, crop_revision, crop_path, crop_px)
               JOIN recording_imports j ON j.id=r.run_id
               WHERE j.id=%s AND j.completed AND j.state='embedding'
                 AND j.active_reid_models IS NOT NULL AND r.status='pending'
               ORDER BY a.track_key LIMIT %s""", (job_id, limit),
        ).fetchall()

    @staticmethod
    def save_outcome(connection, job, outcome):
        key, revision, path = outcome.key
        with connection.transaction():
            active = connection.execute(
                """SELECT active_reid_models FROM recording_imports
                   WHERE id=%s AND claim_generation=%s AND state='embedding' AND completed FOR UPDATE""",
                (job["id"], job["claim_generation"]),
            ).fetchone()
            if not active or not active["active_reid_models"]:
                return False
            vector = json.dumps(outcome.vector, allow_nan=False) if outcome.vector is not None else None
            saved = connection.execute(
                """UPDATE track_reid r SET status=%s, embedding=%s::halfvec, error_code=%s,
                          model_id=%s, checkpoint_sha256=%s, preprocess_version=%s,
                          embedded_at=CASE WHEN %s::text='succeeded' THEN now() END
                   FROM track_appearance a
                   WHERE r.run_id=%s AND r.track_key=%s AND r.crop_revision=%s AND r.crop_path=%s
                     AND (a.run_id,a.track_key,a.crop_revision,a.crop_path,a.crop_px) =
                         (r.run_id,r.track_key,r.crop_revision,r.crop_path,r.crop_px)
                     AND r.status='pending' AND r.reid_kind=%s AND (%s::jsonb ->> a.class)=%s""",
                (outcome.state, vector, outcome.failure, outcome.model.stored_id, outcome.model.checkpoint,
                 outcome.model.preprocess, outcome.state, job["id"], key, revision, path, outcome.model.family,
                 Jsonb(active["active_reid_models"]), outcome.model.key),
            )
            return saved.rowcount == 1

    @staticmethod
    def counts(connection, job_ids):
        return connection.execute(
            """SELECT a.run_id AS job_id,
                      count(*) FILTER (WHERE r.status IS NULL OR r.status='pending') AS pending,
                      count(*) FILTER (WHERE r.status='succeeded') AS searchable,
                      count(*) FILTER (WHERE r.status='failed') AS failed,
                      count(*) FILTER (WHERE r.status='skipped') AS skipped
               FROM track_appearance a
               LEFT JOIN track_reid r USING (run_id, track_key, crop_revision, crop_path, crop_px)
               WHERE a.run_id=ANY(%s) GROUP BY a.run_id""", (job_ids,),
        ).fetchall()


class Database:
    def __init__(self, dsn: str, schema: str = "reid_pipeline"):
        self.dsn = dsn
        self.schema = schema
        self.evidence = EvidenceStore()

    def connect(self):
        connection = psycopg.connect(self.dsn, autocommit=True, row_factory=dict_row, connect_timeout=5)
        try:
            connection.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(self.schema)))
        except BaseException:
            connection.close()
            raise
        return connection

    def initialize(self):
        with self.connect() as connection, connection.transaction():
            connection.execute("SELECT pg_advisory_xact_lock(2711906, hashtext(%s))", (self.schema,))
            # PostgreSQL checks database CREATE even for CREATE SCHEMA IF NOT EXISTS.
            # A pre-provisioned schema owner only needs privileges inside that schema.
            schema = connection.execute(
                "SELECT current_schema() AS active FROM pg_catalog.pg_namespace WHERE nspname = %s",
                (self.schema,),
            ).fetchone()
            if schema is None:
                connection.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(self.schema)))
            elif schema["active"] != self.schema:
                # Never run unqualified table DDL in public if the target lacks USAGE.
                raise psycopg.errors.InsufficientPrivilege("The configured ReID schema is not accessible.")
            install_schema(connection, self.schema)

    @contextmanager
    def own_runtime(self):
        with self.connect() as connection:
            record = connection.execute(
                "SELECT pg_try_advisory_lock(2711907, hashtext(%s)) AS acquired", (self.schema,)
            ).fetchone()
            if not record["acquired"]:
                raise RuntimeError("Another recording worker already owns this library.")
            yield connection

    @staticmethod
    def recover(connection):
        # Only run after acquiring the exclusive runtime lock.
        connection.execute("""UPDATE recording_imports SET state='queued', updated_at=now()
                              WHERE state='indexing' AND NOT completed""")

    def retry(self, job_id):
        with self.connect() as connection:
            return connection.execute(
                """UPDATE recording_imports SET state=CASE WHEN completed THEN 'embedding' ELSE 'queued' END,
                          claim_generation=claim_generation+1, failure_code=NULL, failure_message=NULL, updated_at=now()
                   WHERE id=%s AND state IN ('incomplete','stopped')
                   RETURNING id AS job_id, state""", (job_id,),
            ).fetchone()

    def register(self, recording, job_id, pipeline_identity, models=None):
        span = file_span(recording["source_key"]) or file_span(recording.get("filename") or "")
        recording = {**recording, "run": job_id, "capture_start": span[0] if span else None}
        with self.connect() as connection, connection.transaction():
            connection.execute(
                """INSERT INTO stream_runs (run_id, stream_id, url, is_file, recording_id, content_identity,
                                            recorded_start, duration_sec, capture_start, width, height, fps)
                   VALUES (%(run)s, %(source_key)s, %(storage_key)s, true, %(id)s, %(content_identity)s,
                           %(recorded_start)s, %(duration_sec)s, %(capture_start)s, %(width)s, %(height)s, %(fps)s)""",
                {"width": None, "height": None, "fps": None, **recording},
            )
            connection.execute(
                """INSERT INTO recording_imports (id, source_id, pipeline_key, active_reid_models)
                   VALUES (%s, %s, %s, %s)""",
                (job_id, str(job_id), json.dumps(pipeline_identity, sort_keys=True), Jsonb(models) if models else None),
            )
            connection.execute(
                """INSERT INTO recording_times (source_id,start_utc,end_utc,provenance,frame_clock)
                   SELECT run_id::text, recorded_start, recorded_start + duration_sec * interval '1 second',
                          'operator', true FROM stream_runs
                   WHERE run_id=%s AND recorded_start IS NOT NULL AND duration_sec > 0""", (job_id,),
            )
            if "bytes" in recording:
                connection.execute(
                    """INSERT INTO indexed_files (path,bytes,mtime,stream_id,run_id,seconds)
                       VALUES (%(storage_key)s,%(bytes)s,%(mtime)s,%(source_key)s,%(run)s,%(duration_sec)s)""",
                    recording,
                )

    @staticmethod
    def claim(connection):
        return connection.execute(
            """WITH queued AS (
                 SELECT id FROM recording_imports WHERE state = 'queued'
                 ORDER BY created_at, id LIMIT 1 FOR UPDATE SKIP LOCKED
               ), claimed AS (
                 UPDATE recording_imports AS job
                 SET state = 'indexing', updated_at = now(), claim_generation = claim_generation + 1,
                     failure_code = null, failure_message = null
                 FROM queued WHERE job.id = queued.id RETURNING job.*
               )
               SELECT c.*, c.pipeline_key::jsonb AS pipeline_identity, c.resume_state AS checkpoint,
                      r.recording_id, r.stream_id AS source_key, r.url AS storage_key, r.content_identity,
                      r.recorded_start, r.duration_sec
               FROM claimed AS c JOIN stream_runs AS r ON r.run_id = c.id"""
        ).fetchone()

    @staticmethod
    def require_claim(connection, job):
        valid = connection.execute(
            """SELECT id FROM recording_imports WHERE id = %s AND claim_generation = %s AND state = 'indexing'
               FOR UPDATE""",
            (job["id"], job["claim_generation"]),
        ).fetchone()
        if valid is None:
            raise ClaimLost("This worker no longer owns the import.")

    @staticmethod
    def _write_raw(connection, job, detections: tuple[RawDetection, ...]):
        model_id = job["pipeline_identity"]["detector"].get("artifact", "unknown")
        # Isolate optional telemetry errors in a savepoint, inside the checkpoint transaction.
        try:
            with connection.transaction(), connection.cursor() as cur:
                cur.executemany(
                    """INSERT INTO detections (run_id, stream_id, wall_ts, frame_ts, track_key,
                                              class, score, bbox, model_id, recorded_at)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                    ((job["id"], job["source_key"], d.wall_ts, d.frame_ts, d.track_key,
                      d.label, d.score, list(d.bbox), model_id, occurrence_time(job["recorded_start"], d.frame_ts))
                     for d in detections),
                )
        except psycopg.Error as exc:
            log.warning("Could not write raw detections for recording %s: %s", job["id"], exc)

    def save_window(self, connection, job, window: Window, tracks: list[Track], checkpoint: dict):
        with connection.transaction():
            self.require_claim(connection, job)
            updated = connection.execute(
                """UPDATE recording_imports SET checkpoint_seq=%s, checkpoint_end=%s, resume_state=%s,
                          updated_at=now() WHERE id=%s AND checkpoint_seq=%s""",
                (window.sequence, checkpoint["offset"], Jsonb(checkpoint), job["id"], window.sequence-1),
            )
            if updated.rowcount != 1 or checkpoint["sequence"] != window.sequence:
                raise ClaimLost("The checkpoint boundary is not contiguous.")
            if window.raw_detections:
                self._write_raw(connection, job, window.raw_detections)
            self.evidence.publish(connection, job, tracks)
            meta = window.metadata
            connection.execute(
                """WITH clip AS (
                     INSERT INTO clip_vectors (run_id, stream_id, wall_ts, stream_ts, clip_start, clip_end, media_ts,
                                               window_sequence, model_id, embedding, recorded_at, capture_ts)
                     SELECT run_id, stream_id, now(), %s, %s, %s, %s, %s, %s, %s::vector,
                            recorded_start + %s * interval '1 second', capture_start + %s * interval '1 second'
                     FROM stream_runs WHERE run_id=%s RETURNING id, run_id, stream_id, wall_ts
                   )
                   INSERT INTO clip_cv (clip_id,run_id,stream_id,wall_ts,counts,classes,zones,track_ids,model_id,
                                        detect_fps,detection_metadata)
                   SELECT id, run_id, stream_id, wall_ts, %s, %s, %s, %s, %s, %s, %s FROM clip""",
                (window.start, window.start, window.end, window.start, window.sequence, window.scene_model,
                 json.dumps(window.scene_vector, allow_nan=False) if window.scene_vector else None,
                 window.start, window.start, job["id"], Jsonb(meta.get("confirmed_tracks_by_class", {})),
                 meta.get("classes", []), Jsonb(meta.get("zone_counts", {})), meta.get("track_ids", []),
                 meta.get("detector", {}).get("artifact", "unknown"), meta.get("detect_fps", 2), Jsonb(meta)),
            )
            connection.execute("UPDATE indexed_files SET windows=%s, rows_written=%s WHERE run_id=%s",
                               (window.sequence, window.sequence, job["id"]))

    def finish_index(self, connection, job):
        with connection.transaction():
            self.require_claim(connection, job)
            connection.execute(
                """UPDATE recording_imports SET state='embedding', completed=true, completed_at=now(), updated_at=now()
                   WHERE id = %s""",
                (job["id"],),
            )

            connection.execute("UPDATE indexed_files SET status='indexed', indexed_at=now() WHERE run_id=%s",
                               (job["id"],))

    @staticmethod
    def flag_incomplete(connection, job, code, reason, *, active_state="indexing"):
        connection.execute(
            """UPDATE recording_imports SET state = 'incomplete', failure_code = %s, failure_message = %s, updated_at = now()
               WHERE id = %s AND claim_generation = %s AND state = %s""",
            (code, reason, job["id"], job["claim_generation"], active_state),
        )

    @staticmethod
    def next_identity_job(connection):
        return connection.execute(
            """SELECT id, claim_generation FROM recording_imports
               WHERE state = 'embedding' AND completed
               ORDER BY created_at, id LIMIT 1"""
        ).fetchone()

    @staticmethod
    def activate_identity_models(connection, job, identities):
        with connection.transaction():
            result = connection.execute(
                """UPDATE recording_imports SET active_reid_models = %s
                   WHERE id = %s AND claim_generation = %s AND state = 'embedding' AND completed
                     AND (active_reid_models IS NULL OR active_reid_models = %s)""",
                (Jsonb(identities), job["id"], job["claim_generation"], Jsonb(identities)),
            )
            if result.rowcount != 1:
                return False
            # Retry once on entry to post-index work, never inside the batch loop.
            connection.execute(
                """UPDATE track_reid r SET status='pending', error_code=NULL, error_detail=NULL,
                          model_id=NULL, checkpoint_sha256=NULL, preprocess_version=NULL, embedded_at=NULL
                   FROM track_appearance a
                   WHERE r.run_id=%s AND r.status='failed' AND
                   (a.run_id,a.track_key,a.crop_revision,a.crop_path,a.crop_px) =
                   (r.run_id,r.track_key,r.crop_revision,r.crop_path,r.crop_px)""", (job["id"],),
            )
            return True

    def finalize(self, connection, job):
        with connection.transaction():
            receipt = connection.execute(
                """SELECT completed, active_reid_models FROM recording_imports
                   WHERE id = %s AND claim_generation = %s AND state = 'embedding' FOR UPDATE""",
                (job["id"], job["claim_generation"]),
            ).fetchone()
            if receipt is None:
                return
            counts = self.evidence.counts(connection, [job["id"]])
            totals = counts[0] if counts else {"pending": 0, "failed": 0}
            if not receipt["completed"]:
                issue = ("recording_pending", "Recording indexing has not finished.")
            elif not receipt["active_reid_models"]:
                issue = ("reid_unavailable", "The job has no active identity models.")
            elif totals["failed"]:
                issue = ("identity_failed", "One or more current crops could not be embedded.")
            elif totals["pending"]:
                issue = ("identity_pending", "Current crops still need identity outcomes.")
            else:
                issue = None
            connection.execute(
                """UPDATE recording_imports SET state = %s, failure_code = %s, failure_message = %s, updated_at = now()
                   WHERE id = %s""",
                ("incomplete" if issue else "complete", *(issue or (None, None)), job["id"]),
            )

    def progress(self, job_id: UUID | None, limit=100):
        with self.connect() as connection, connection.transaction():
            connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            jobs = connection.execute(
                """SELECT j.id AS job_id, r.recording_id, j.state, j.completed AS recording_indexed, j.failure_code,
                          j.failure_message, j.updated_at, r.stream_id AS source_key, r.recorded_start, r.duration_sec,
                          j.checkpoint_end AS last_committed_offset
                   FROM recording_imports AS j JOIN stream_runs AS r ON r.run_id = j.id
                   WHERE (%s::uuid IS NULL OR j.id = %s)
                   ORDER BY j.created_at DESC, j.id DESC LIMIT %s""",
                (job_id, job_id, limit),
            ).fetchall()
            if not jobs:
                return []
            totals = {
                row["job_id"]: {key: row[key] for key in ("pending", "searchable", "failed", "skipped")}
                for row in self.evidence.counts(connection, [job["job_id"] for job in jobs])
            }
            for job in jobs:
                job["counts"] = totals.get(job["job_id"], dict.fromkeys(("pending", "searchable", "failed", "skipped"), 0))
                code, reason = job.pop("failure_code"), job.pop("failure_message")
                job["failure"] = {"code": code, "message": reason} if code else None
            return jobs
