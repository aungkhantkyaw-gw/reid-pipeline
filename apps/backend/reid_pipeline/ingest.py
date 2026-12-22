from contextlib import closing
from datetime import datetime
import logging
import math
from threading import Event, Thread
from uuid import uuid4

import psycopg

from .checkpoint import Checkpoint, occurrence_time, resume_frames
from .config import Settings
from .database import ClaimLost, Database, Window, track_identity
from .detector import TorchDetector, sha256_file
from .identity_work import IdentityIndexer
from .media import InvalidMedia, MediaStore
from .reid import ReidEncoder
from .video import CapabilityError, Nvdec, VideoError, load_cuda, probe_video


log = logging.getLogger(__name__)


class Interrupted(RuntimeError):
    pass


class Indexer:
    def __init__(self, settings, database, media, decoder, detector):
        self.settings = settings
        self.database = database
        self.media = media
        self.decoder = decoder
        self.detector = detector

    def identity(self):
        return {
            "decoder": "nvdec-rgbp-display-pts-v1",
            "tracker": "class-iou-two-pass-v1",
            "detector": self.detector.identity,
            "sample_fps": self.settings.sample_fps,
            "window_sec": self.settings.window_sec,
            "stride_sec": self.settings.stride_sec,
        }

    def index(self, connection, job, stop):
        if job["pipeline_identity"] != self.identity():
            raise VideoError("The recording belongs to a different pipeline configuration.")
        path = self.media.resolve(job["storage_key"])
        if sha256_file(path) != job["content_identity"]:
            raise VideoError("The managed recording changed after it was submitted.")
        checkpoint = Checkpoint.restore(job["checkpoint"])
        dirty = {}
        last_committed_sample = checkpoint.sample_ordinal
        fps = self.settings.sample_fps
        with closing(resume_frames(self.decoder, path, checkpoint)) as frames:
            for frame in frames:
                self._check_stop(stop)
                if frame.offset_sec + 1e-8 < checkpoint.next_sample / fps:
                    continue
                while frame.offset_sec >= checkpoint.window_start + self.settings.window_sec:
                    if not checkpoint.samples:
                        away = frame.offset_sec - (checkpoint.window_start + self.settings.window_sec)
                        checkpoint.window_start += (math.floor(away / self.settings.stride_sec) + 1) * self.settings.stride_sec
                        break
                    self.commit_window(connection, job, checkpoint, dirty, checkpoint.window_start + self.settings.window_sec, stop)
                    last_committed_sample = checkpoint.sample_ordinal
                observations = self.detector.detect(frame.rgb)
                seen = checkpoint.tracker.update(observations, frame)
                dirty.update((track.key, track) for track in seen)
                checkpoint.accept_sample(frame, fps, seen)
        self._check_stop(stop)
        if not checkpoint.sample_ordinal:
            raise VideoError("The recording returned no usable detection samples.")
        if checkpoint.sample_ordinal > last_committed_sample:
            end = min(checkpoint.window_start + self.settings.window_sec, checkpoint.offset + 1 / fps)
            self.commit_window(connection, job, checkpoint, dirty, end, stop)
        self.database.finish_index(connection, job)

    def commit_window(self, connection, job, checkpoint, dirty, end, stop):
        self._check_stop(stop)
        observed = {key: track for key, track in dirty.items() if track.confirmed}
        evidence = {**checkpoint.tracker.active, **observed}
        for track in evidence.values():
            if track.best is not None and track.best.jpeg is not None:
                track.best.key = self.media.publish_crop(track_identity(job["id"], track.key), track.best.jpeg)
                track.best.jpeg = None
        confirmed = {key: track.label for key, track in evidence.items() if track.confirmed}
        labels = {}
        samples = []
        for sample in checkpoint.samples:
            known = {**sample.get("confirmed", {}), **{
                str(key): confirmed[key] for key in sample["tracks"] if key in confirmed
            }}
            samples.append({**sample, "confirmed": known})
            for key, label in known.items():
                labels.setdefault(label, set()).add(key)
        window = Window(checkpoint.sequence + 1, checkpoint.window_start, end, {
            "sample_count": len(samples),
            "frames": samples,
            "confirmed_tracks_by_class": {label: len(keys) for label, keys in labels.items()},
        })
        checkpoint.samples = samples
        checkpoint.advance_window(self.settings.stride_sec)
        self._check_stop(stop)
        self.database.save_window(
            connection, job, window, list(observed.values()), checkpoint.serialize(),
        )
        dirty.clear()

    @staticmethod
    def _check_stop(stop):
        if stop.is_set():
            raise Interrupted("Indexing stopped at the last durable recording checkpoint.")


class RecordingWorker:
    def __init__(self, database: Database, indexer: Indexer, configure, identity=None):
        self.database = database
        self.indexer = indexer
        self.configure = configure
        self.identity = identity
        self.stop = Event()
        self.wake = Event()
        self.started = Event()
        self.status = {"available": False, "code": "starting", "message": "Recording worker is starting."}
        self.thread = Thread(target=self.run, name="recording-worker", daemon=True)

    def start(self):
        self.thread.start()

    def close(self):
        self.stop.set()
        self.wake.set()
        self.thread.join(timeout=15)

    def run(self):
        try:
            self.configure()
            self.database.initialize()
            with self.database.own_runtime() as connection:
                self.status = {"available": True}
                self.started.set()
                while not self.stop.is_set():
                    self.wake.clear()
                    if self.identity and self.reid_status()["available"]:
                        indexed = self.database.next_identity_job(connection)
                        if indexed is not None:
                            self.process_identity_claim(connection, indexed)
                            continue
                    job = self.database.claim(connection)
                    if job is None:
                        self.wake.wait(1)
                        continue
                    self.process_claim(connection, job)
        except CapabilityError as exc:
            self.status = {"available": False, "code": exc.code, "message": str(exc)}
        except (psycopg.Error, OSError, RuntimeError):
            log.exception("The recording worker is unavailable")
            self.status = {
                "available": False, "code": "worker_unavailable",
                "message": "The recording worker could not start or keep its local index connection.",
            }
        finally:
            if self.status["available"]:
                self.status = {"available": False, "code": "worker_stopped", "message": "Recording worker is stopped."}
            self.started.set()

    def process_claim(self, connection, job):
        try:
            self.indexer.index(connection, job, self.stop)
        except ClaimLost:
            log.info("Discarded a stale recording claim for job %s", job["id"])
        except Interrupted as exc:
            self.database.flag_incomplete(connection, job, "indexing_interrupted", str(exc))
        except VideoError as exc:
            self.database.flag_incomplete(connection, job, "recording_index_failed", str(exc))
        except Exception:
            log.exception("Recording indexing failed for job %s", job["id"])
            self.database.flag_incomplete(
                connection, job, "recording_index_failed",
                "Detection or local storage failed before the next window could be saved.",
            )

    def process_identity_claim(self, connection, job):
        try:
            if not self.identity.prepare(connection, job):
                self.database.flag_incomplete(
                    connection, job, "reid_model_changed", "The indexed recording belongs to a different ReID configuration.",
                    active_state="embedding",
                )
                return
            while not self.stop.is_set() and self.identity.embed_batch(connection, job, self.stop):
                pass
            if not self.stop.is_set():
                self.database.finalize(connection, job)
        except (OSError, RuntimeError, psycopg.Error):
            log.exception("Identity indexing failed for job %s", job["id"])
            self.database.flag_incomplete(
                connection, job, "identity_index_failed", "The current identity outcomes could not be saved.",
                active_state="embedding",
            )

    def reid_status(self):
        return self.identity.encoder.status if self.identity else {"available": False, "code": "capability_pending"}

    def import_status(self):
        if self.status["available"] and self.identity and not self.reid_status()["available"]:
            return self.reid_status()
        return self.status

    def require_ready(self):
        status = self.import_status()
        if not status["available"] or self.stop.is_set():
            raise CapabilityError(
                status.get("code", "worker_stopped"), status.get("message", "Recording worker is stopped."),
            )


class IngestionService:
    def __init__(self, settings: Settings, database: Database, media: MediaStore, worker: RecordingWorker):
        self.settings, self.database, self.media, self.worker = settings, database, media, worker

    def accept(self, source, source_key: str, recorded_start: datetime | None):
        self.worker.require_ready()
        source_key = source_key.strip()
        if not source_key or len(source_key) > 128 or not source_key.isprintable():
            raise InvalidMedia("Enter a printable source identifier of 1 to 128 characters.")
        if recorded_start is not None:
            try:
                recorded_start = occurrence_time(recorded_start, 0)
            except (ValueError, OverflowError) as exc:
                raise InvalidMedia("Recording start must be a valid time with a UTC offset.") from exc
        recording_id, job_id = uuid4(), uuid4()
        with self.media.stage_recording(source, self.settings.max_upload_bytes) as staged:
            info = probe_video(staged.path)
            self.worker.require_ready()
            key = self.media.promote_recording(staged, recording_id)
            recording = {
                "id": recording_id, "source_key": source_key, "storage_key": key,
                "content_identity": staged.content_identity, "recorded_start": recorded_start,
                "duration_sec": info.duration_sec,
            }
            identity = self.worker.identity
            models = identity.encoder.active_identities() if identity else None
            self.database.register(recording, job_id, self.worker.indexer.identity(), models)
        self.worker.wake.set()
        return {"recording_id": recording_id, "job_id": job_id, "state": "queued"}


def build_service(settings: Settings) -> IngestionService:
    database, media = Database(settings.dsn), MediaStore(settings.media_root)
    decoder = Nvdec(settings.gpu)
    detector = TorchDetector(settings.detector_manifest, settings.gpu)
    indexer = Indexer(settings, database, media, decoder, detector)

    reid = ReidEncoder(settings.reid_manifest, settings.gpu)
    identity = IdentityIndexer(database, media, reid)

    def configure():
        try:
            torch = load_cuda(settings.gpu)
        except CapabilityError as exc:
            reid.status = {"available": False, "code": exc.code, "message": str(exc)}
            raise
        try:
            reid.initialize(torch)
        except CapabilityError:
            log.warning("Local ReID models could not be initialized", exc_info=True)
        decoder.initialize(torch)
        detector.initialize(torch)

    return IngestionService(settings, database, media, RecordingWorker(database, indexer, configure, identity))
