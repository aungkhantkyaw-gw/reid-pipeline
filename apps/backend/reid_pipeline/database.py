from contextlib import contextmanager
from dataclasses import dataclass
from importlib.resources import files
from uuid import UUID, uuid5

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .tracking import REID_CLASSES, Track


class ClaimLost(RuntimeError):
    pass


@dataclass(frozen=True)
class Window:
    sequence: int
    start: float
    end: float
    metadata: dict


def track_identity(job_id: UUID, key: int) -> UUID:
    return uuid5(job_id, str(key))


class EvidenceStore:
    """Owns the track, crop revision and current identity read model."""

    def publish(self, connection, job: dict, tracks: list[Track]) -> None:
        for track in tracks:
            identity = track_identity(job["id"], track.key)
            row = connection.execute(
                """INSERT INTO track (id, recording_id, tracking_run_id, track_key, object_class, first_sec, last_sec)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (id) DO UPDATE SET last_sec = EXCLUDED.last_sec
                   RETURNING current_crop_revision""",
                (identity, job["recording_id"], job["id"], track.key, track.label, track.first_sec, track.last_sec),
            ).fetchone()
            if track.best is not None:
                self._publish_crop(connection, identity, row["current_crop_revision"], track.best)

    @staticmethod
    def _publish_crop(connection, track_id, revision, crop):
        if not crop.key:
            raise ValueError("Cannot publish a crop that has no durable media key.")
        if revision is not None:
            current = connection.execute(
                "SELECT area_pixels FROM track_crop WHERE track_id = %s AND revision = %s",
                (track_id, revision),
            ).fetchone()
            if current["area_pixels"] >= crop.area_pixels:
                return
        new_revision = (revision or 0) + 1
        connection.execute(
            """INSERT INTO track_crop (track_id, revision, snapshot_key, area_pixels, media_offset_sec)
               VALUES (%s, %s, %s, %s, %s)""",
            (track_id, new_revision, crop.key, crop.area_pixels, crop.offset_sec),
        )
        connection.execute(
            "UPDATE track SET current_crop_revision = %s WHERE id = %s", (new_revision, track_id)
        )

    @staticmethod
    def counts(connection, job_ids):
        return connection.execute(
            """SELECT t.tracking_run_id AS job_id,
                      count(*) FILTER (WHERE (r.state IS NULL AND t.object_class = ANY(%s))
                                       OR r.state = 'pending') AS pending,
                      count(*) FILTER (WHERE r.state = 'succeeded') AS searchable,
                      count(*) FILTER (WHERE r.state = 'failed') AS failed,
                      count(*) FILTER (WHERE (r.state IS NULL AND NOT (t.object_class = ANY(%s)))
                                       OR r.state = 'skipped') AS skipped
               FROM track AS t JOIN import_job AS j ON j.id = t.tracking_run_id
               LEFT JOIN identity_outcome AS r
                 ON r.track_id = t.id AND r.crop_revision = t.current_crop_revision
                 AND r.model_identity = j.active_reid_model_identity
               WHERE t.current_crop_revision IS NOT NULL AND t.tracking_run_id = ANY(%s)
               GROUP BY t.tracking_run_id""",
            (sorted(REID_CLASSES), sorted(REID_CLASSES), job_ids),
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
            connection.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(self.schema)))
            connection.execute(files("reid_pipeline").joinpath("schema.sql").read_text(encoding="utf-8"))

    @contextmanager
    def own_runtime(self):
        with self.connect() as connection:
            record = connection.execute(
                "SELECT pg_try_advisory_lock(2711907, hashtext(%s)) AS acquired", (self.schema,)
            ).fetchone()
            if not record["acquired"]:
                raise RuntimeError("Another recording worker already owns this library.")
            yield connection

    def register(self, recording, job_id, pipeline_identity):
        with self.connect() as connection, connection.transaction():
            connection.execute(
                """INSERT INTO recording (id, source_key, storage_key, content_identity, recorded_start, duration_sec)
                   VALUES (%(id)s, %(source_key)s, %(storage_key)s, %(content_identity)s, %(recorded_start)s, %(duration_sec)s)""",
                recording,
            )
            connection.execute(
                "INSERT INTO import_job (id, recording_id, pipeline_identity) VALUES (%s, %s, %s)",
                (job_id, recording["id"], Jsonb(pipeline_identity)),
            )

    @staticmethod
    def claim(connection):
        return connection.execute(
            """WITH queued AS (
                 SELECT id FROM import_job WHERE state = 'queued'
                 ORDER BY created_at, id LIMIT 1 FOR UPDATE SKIP LOCKED
               ), claimed AS (
                 UPDATE import_job AS job
                 SET state = 'indexing', updated_at = now(), claim_generation = claim_generation + 1,
                     failure_code = null, failure_message = null
                 FROM queued WHERE job.id = queued.id RETURNING job.*
               )
               SELECT c.*, r.storage_key, r.content_identity, r.recorded_start, r.duration_sec, cp.state AS checkpoint
               FROM claimed AS c JOIN recording AS r ON r.id = c.recording_id
               LEFT JOIN recording_checkpoint AS cp ON cp.job_id = c.id"""
        ).fetchone()

    @staticmethod
    def require_claim(connection, job):
        valid = connection.execute(
            """SELECT id FROM import_job WHERE id = %s AND claim_generation = %s AND state = 'indexing'
               FOR UPDATE""",
            (job["id"], job["claim_generation"]),
        ).fetchone()
        if valid is None:
            raise ClaimLost("This worker no longer owns the import.")

    def save_window(self, connection, job, window: Window, tracks: list[Track], checkpoint: dict):
        with connection.transaction():
            self.require_claim(connection, job)
            previous = connection.execute(
                "SELECT sequence FROM recording_checkpoint WHERE job_id = %s", (job["id"],)
            ).fetchone()
            expected = (previous["sequence"] if previous else 0) + 1
            if window.sequence != expected or checkpoint["sequence"] != expected:
                raise ClaimLost("The checkpoint boundary is not contiguous.")
            self.evidence.publish(connection, job, tracks)
            connection.execute(
                """INSERT INTO clip_window (recording_id, job_id, window_sequence, start_sec, end_sec, detection_metadata)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                (job["recording_id"], job["id"], window.sequence, window.start, window.end, Jsonb(window.metadata)),
            )
            connection.execute(
                """INSERT INTO recording_checkpoint (job_id, sequence, offset_sec, state)
                   VALUES (%s, %s, %s, %s) ON CONFLICT (job_id) DO UPDATE
                   SET sequence = EXCLUDED.sequence, offset_sec = EXCLUDED.offset_sec, state = EXCLUDED.state""",
                (job["id"], expected, checkpoint["offset"], Jsonb(checkpoint)),
            )
            connection.execute("UPDATE import_job SET updated_at = now() WHERE id = %s", (job["id"],))

    def finish_index(self, connection, job):
        with connection.transaction():
            self.require_claim(connection, job)
            connection.execute(
                """UPDATE import_job SET state = 'embedding', recording_indexed = true, updated_at = now()
                   WHERE id = %s""",
                (job["id"],),
            )

    @staticmethod
    def flag_incomplete(connection, job, code, reason):
        connection.execute(
            """UPDATE import_job SET state = 'incomplete', failure_code = %s, failure_message = %s, updated_at = now()
               WHERE id = %s AND claim_generation = %s AND state = 'indexing'""",
            (code, reason, job["id"], job["claim_generation"]),
        )

    def progress(self, job_id: UUID | None, limit=100):
        with self.connect() as connection, connection.transaction():
            connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            jobs = connection.execute(
                """SELECT j.id AS job_id, j.recording_id, j.state, j.recording_indexed, j.failure_code,
                          j.failure_message, j.updated_at, r.source_key, r.recorded_start, r.duration_sec,
                          cp.offset_sec AS last_committed_offset
                   FROM import_job AS j JOIN recording AS r ON r.id = j.recording_id
                   LEFT JOIN recording_checkpoint AS cp ON cp.job_id = j.id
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
