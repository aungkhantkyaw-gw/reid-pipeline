from contextlib import contextmanager
from dataclasses import dataclass
from importlib.resources import files
from hashlib import sha256
import json

from uuid import UUID, uuid5

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .capture_time import file_span
from .reid import CLASS_FAMILIES
from .tracking import Track


class ClaimLost(RuntimeError):
    pass


@dataclass(frozen=True)
class Window:
    sequence: int
    start: float
    end: float
    metadata: dict
    scene_model: str | None = None
    scene_vector: list[float] | None = None


def track_identity(job_id: UUID, key: int) -> UUID:
    return uuid5(job_id, str(key))


class EvidenceStore:
    """Owns the track, crop revision and current identity read model."""

    def publish(self, connection, job: dict, tracks: list[Track]) -> None:
        for track in tracks:
            identity = track_identity(job["id"], track.key)
            row = connection.execute(
                """INSERT INTO track (id, recording_id, tracking_run_id, track_key, object_class, first_sec, last_sec, details)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (id) DO UPDATE SET last_sec = EXCLUDED.last_sec, details = EXCLUDED.details
                   RETURNING current_crop_revision""",
                (identity, job["recording_id"], job["id"], track.key, track.label, track.first_sec, track.last_sec,
                 Jsonb(track.details)),
            ).fetchone()
            if track.best is not None:
                self._publish_crop(connection, identity, row["current_crop_revision"], track.best, track.details.get("last_wall"))

    @staticmethod
    def _publish_crop(connection, track_id, revision, crop, best_ts):
        if not crop.key:
            raise ValueError("Cannot publish a crop that has no durable media key.")
        if revision is not None:
            current = connection.execute(
                "SELECT height_px FROM track_crop WHERE track_id = %s AND revision = %s",
                (track_id, revision),
            ).fetchone()
            if current["height_px"] is None:
                raise ClaimLost("An area-only crop belongs to an earlier tracking pipeline.")
            if current["height_px"] >= crop.height_px:
                return
        new_revision = (revision or 0) + 1
        connection.execute(
            """INSERT INTO track_crop (track_id, revision, snapshot_key, area_pixels, media_offset_sec, height_px,
                                     snapshot_sha256, best_ts)
               VALUES (%s, %s, %s, %s, %s, %s, %s, to_timestamp(%s))""",
            (track_id, new_revision, crop.key, crop.area_pixels, crop.offset_sec, crop.height_px,
             sha256(crop.jpeg).hexdigest() if crop.jpeg is not None else None, best_ts),
        )
        if crop.jpeg is not None:
            connection.execute(
                """INSERT INTO crop_publication (track_id, revision, jpeg) VALUES (%s, %s, %s)
                   ON CONFLICT (track_id) DO UPDATE SET revision = EXCLUDED.revision, jpeg = EXCLUDED.jpeg""",
                (track_id, new_revision, crop.jpeg),
            )
        connection.execute(
            "UPDATE track SET current_crop_revision = %s WHERE id = %s", (new_revision, track_id)
        )

    @staticmethod
    def flush_crops(connection, media):
        # The single worker owns publication. Rollback or a crash leaves bytes for replay.
        while True:
            with connection.transaction():
                rows = connection.execute(
                    """SELECT p.track_id, p.revision, p.jpeg, t.tracking_run_id, t.track_key,
                              t.current_crop_revision, c.snapshot_sha256
                       FROM crop_publication p JOIN track t ON t.id = p.track_id
                       JOIN track_crop c USING (track_id, revision)
                       ORDER BY p.track_id LIMIT 32 FOR UPDATE OF p, t"""
                ).fetchall()
                for row in rows:
                    if row["revision"] == row["current_crop_revision"]:
                        if sha256(row["jpeg"]).hexdigest() != row["snapshot_sha256"]:
                            raise OSError("Invalid staged crop.")
                        media.publish_crop(row["tracking_run_id"], row["track_key"], row["jpeg"])
                    connection.execute("DELETE FROM crop_publication WHERE track_id = %s", (row["track_id"],))
                if len(rows) < 32:
                    return

    @staticmethod
    def pending(connection, job_id, limit):
        return connection.execute(
            """SELECT t.id AS track_id, t.object_class, c.revision, c.snapshot_key, c.snapshot_sha256
               FROM track AS t JOIN import_job AS j ON j.id = t.tracking_run_id
               JOIN track_crop AS c ON c.track_id = t.id AND c.revision = t.current_crop_revision
               LEFT JOIN identity_outcome AS outcome
                 ON outcome.track_id = c.track_id AND outcome.crop_revision = c.revision
                 AND outcome.model_identity = coalesce(j.active_reid_models ->> t.object_class,
                                                       j.active_reid_models ->> '*')
               WHERE j.id = %s AND j.recording_indexed AND j.state = 'embedding'
                 AND j.active_reid_models IS NOT NULL
                 AND (outcome.state IS NULL OR outcome.state = 'pending')
               ORDER BY t.track_key LIMIT %s""",
            (job_id, limit),
        ).fetchall()

    @staticmethod
    def save_outcome(connection, job, outcome):
        track_id, revision = outcome.key
        with connection.transaction():
            active = connection.execute(
                """SELECT active_reid_models FROM import_job
                   WHERE id = %s AND claim_generation = %s AND state = 'embedding' AND recording_indexed
                   FOR UPDATE""",
                (job["id"], job["claim_generation"]),
            ).fetchone()
            if active is None or active["active_reid_models"] is None:
                return False
            track = connection.execute(
                """SELECT object_class FROM track
                   WHERE tracking_run_id = %s AND id = %s AND current_crop_revision = %s FOR UPDATE""",
                (job["id"], track_id, revision),
            ).fetchone()
            models = active["active_reid_models"]
            if track is None or models.get(track["object_class"], models.get("*")) != outcome.model.key:
                return False
            vector = json.dumps(outcome.vector, allow_nan=False) if outcome.vector is not None else None
            saved = connection.execute(
                """INSERT INTO identity_outcome
                     (track_id, crop_revision, model_identity, model_family, checkpoint_identity,
                      preprocess_version, state, vector, failure_code)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s::halfvec, %s)
                   ON CONFLICT (track_id, crop_revision, model_identity) DO UPDATE
                   SET state = EXCLUDED.state, vector = EXCLUDED.vector, failure_code = EXCLUDED.failure_code
                   WHERE identity_outcome.state = 'pending'""",
                (track_id, revision, outcome.model.key, outcome.model.family, outcome.model.checkpoint,
                 outcome.model.preprocess, outcome.state, vector, outcome.failure),
            )
            return saved.rowcount == 1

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
                 AND r.model_identity = coalesce(j.active_reid_models ->> t.object_class,
                                                 j.active_reid_models ->> '*', j.active_reid_model_identity)
               WHERE t.current_crop_revision IS NOT NULL AND t.tracking_run_id = ANY(%s)
               GROUP BY t.tracking_run_id""",
            (sorted(CLASS_FAMILIES), sorted(CLASS_FAMILIES), job_ids),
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

    @staticmethod
    def recover(connection):
        # Only run after acquiring the exclusive runtime lock.
        connection.execute("""UPDATE import_job SET state='queued', updated_at=now()
                              WHERE state='indexing' AND NOT recording_indexed""")

    def retry(self, job_id):
        with self.connect() as connection:
            return connection.execute(
                """UPDATE import_job SET state=CASE WHEN recording_indexed THEN 'embedding' ELSE 'queued' END,
                          claim_generation=claim_generation+1, failure_code=NULL, failure_message=NULL, updated_at=now()
                   WHERE id=%s AND state IN ('incomplete','stopped')
                   RETURNING id AS job_id, state""", (job_id,),
            ).fetchone()

    def register(self, recording, job_id, pipeline_identity, models=None):
        span = file_span(recording["source_key"]) or file_span(recording.get("filename") or "")
        recording = {**recording, "capture_start": span[0] if span else None}
        with self.connect() as connection, connection.transaction():
            connection.execute(
                """INSERT INTO recording (id, source_key, storage_key, content_identity, recorded_start, duration_sec, capture_start)
                   VALUES (%(id)s, %(source_key)s, %(storage_key)s, %(content_identity)s, %(recorded_start)s,
                           %(duration_sec)s, %(capture_start)s)""",
                recording,
            )
            connection.execute(
                "INSERT INTO import_job (id, recording_id, pipeline_identity, active_reid_models) VALUES (%s, %s, %s, %s)",
                (job_id, recording["id"], Jsonb(pipeline_identity), Jsonb(models) if models is not None else None),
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
               SELECT c.*, r.source_key, r.storage_key, r.content_identity, r.recorded_start, r.duration_sec, cp.state AS checkpoint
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
                """INSERT INTO clip_window (recording_id, job_id, window_sequence, start_sec, end_sec, detection_metadata,
                                          wall_ts, scene_model, scene_vector)
                   VALUES (%s, %s, %s, %s, %s, %s, now(), %s, %s::halfvec)""",
                (job["recording_id"], job["id"], window.sequence, window.start, window.end, Jsonb(window.metadata),
                 window.scene_model, json.dumps(window.scene_vector, allow_nan=False) if window.scene_vector else None),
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
    def flag_incomplete(connection, job, code, reason, *, active_state="indexing"):
        connection.execute(
            """UPDATE import_job SET state = 'incomplete', failure_code = %s, failure_message = %s, updated_at = now()
               WHERE id = %s AND claim_generation = %s AND state = %s""",
            (code, reason, job["id"], job["claim_generation"], active_state),
        )

    @staticmethod
    def next_identity_job(connection):
        return connection.execute(
            """SELECT id, claim_generation FROM import_job
               WHERE state = 'embedding' AND recording_indexed
               ORDER BY created_at, id LIMIT 1"""
        ).fetchone()

    @staticmethod
    def activate_identity_models(connection, job, identities):
        with connection.transaction():
            result = connection.execute(
                """UPDATE import_job SET active_reid_models = %s
                   WHERE id = %s AND claim_generation = %s AND state = 'embedding' AND recording_indexed
                     AND (active_reid_models IS NULL OR active_reid_models = %s)""",
                (Jsonb(identities), job["id"], job["claim_generation"], Jsonb(identities)),
            )
            if result.rowcount != 1:
                return False
            # Retry once on entry to post-index work, never inside the batch loop.
            connection.execute(
                """UPDATE identity_outcome o SET state = 'pending', failure_code = NULL
                   FROM track t JOIN import_job j ON j.id = t.tracking_run_id
                   WHERE j.id = %s AND o.track_id = t.id AND o.crop_revision = t.current_crop_revision
                     AND o.model_identity = (j.active_reid_models ->> t.object_class)
                     AND o.state = 'failed'""",
                (job["id"],),
            )
            return True

    def finalize(self, connection, job):
        with connection.transaction():
            receipt = connection.execute(
                """SELECT recording_indexed, active_reid_models FROM import_job
                   WHERE id = %s AND claim_generation = %s AND state = 'embedding' FOR UPDATE""",
                (job["id"], job["claim_generation"]),
            ).fetchone()
            if receipt is None:
                return
            counts = self.evidence.counts(connection, [job["id"]])
            totals = counts[0] if counts else {"pending": 0, "failed": 0}
            if not receipt["recording_indexed"]:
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
                """UPDATE import_job SET state = %s, failure_code = %s, failure_message = %s, updated_at = now()
                   WHERE id = %s""",
                ("incomplete" if issue else "complete", *(issue or (None, None)), job["id"]),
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
