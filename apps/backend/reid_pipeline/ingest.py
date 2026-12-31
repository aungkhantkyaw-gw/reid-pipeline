from contextlib import closing
from concurrent.futures import Future, TimeoutError
from datetime import datetime, timezone
import logging
from queue import Empty, Full, Queue
from threading import Event, Thread
from uuid import uuid4

import psycopg

from .checkpoint import Checkpoint, occurrence_time, resume_frames
from .config import Settings
from .database import ClaimLost, Database, RawDetection, Window
from .detector import TorchDetector, sha256_file
from .identity_work import IdentityIndexer
from .scene import SceneWindow, load_scene
from .media import crop_key, InvalidMedia, MediaStore
from .reid import ReidEncoder
from .tracking import evidence, load_zones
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
        self.scene = None
        self.zones = load_zones(settings.zones_path)

    def identity(self):
        return {
            **({"scene_model": self.scene.key} if self.scene else {}),
            **({"store_raw_detections": True} if self.settings.store_raw_detections else {}),
            "decoder": "frame-pts-v1",
            "zones": {source: [[z.name, [list(point) for point in z.polygon]] for z in zones]
                      for source, zones in self.zones.items()},
            "tracker": "semantic-va-bytetrack-height-v2",
            "detector": self.detector.identity,
            "sample_fps": self.settings.sample_fps,
            "window_sec": self.settings.window_sec,
            "stride_sec": self.settings.stride_sec,
        }

    def index(self, connection, job, stop, service_query=None):
        if job["pipeline_identity"] != self.identity():
            raise VideoError("The recording belongs to a different pipeline configuration.")
        path = self.media.resolve(job["storage_key"])
        if sha256_file(path) != job["content_identity"]:
            raise VideoError("The managed recording changed after it was submitted.")
        checkpoint = Checkpoint.restore(job["checkpoint"])
        dirty = {}
        # Only new samples belong here. The checkpoint's overlapping frames are already durable.
        raw = []
        last_committed_sample = checkpoint.sample_ordinal
        fps = self.settings.sample_fps
        zones = self.zones.get(job["source_key"], ())
        scene = SceneWindow(self.scene, self.settings.window_sec) if self.scene else None
        with closing(resume_frames(self.decoder, path, checkpoint, scene)) as frames:
            for frame in frames:
                self._check_stop(stop)
                if service_query:
                    service_query()
                # Submit the detector sample before the frame closes its window.
                if checkpoint.wants_detection(frame.offset_sec, fps):
                    observations = self.detector.detect(frame.rgb)
                    tracked = checkpoint.tracker.update_frame(observations, frame, zones)
                    if self.settings.store_raw_detections and tracked:
                        wall_ts = datetime.now(timezone.utc)
                        raw.extend(RawDetection(wall_ts, frame.offset_sec, d.track_id, d.cls, d.score, d.bbox)
                                   for d in tracked)
                    dirty.update((d.track_id, d.track) for d in tracked if d.confirmed)
                    checkpoint.accept_sample(frame, tracked)
                if scene:
                    scene.push(frame)
                if checkpoint.push_frame(frame, self.settings.window_sec, self.settings.stride_sec):
                    self.commit_window(connection, job, checkpoint, dirty, raw, frame.offset_sec, stop, scene)
                    last_committed_sample = checkpoint.sample_ordinal
        self._check_stop(stop)
        if not checkpoint.sample_ordinal:
            raise VideoError("The recording returned no usable detection samples.")
        if checkpoint.sample_ordinal > last_committed_sample:
            # Preserve short recordings and confirmed tracks in the unfinished tail.
            end = max(checkpoint.offset, checkpoint.window_start + 1 / fps)
            self.commit_window(connection, job, checkpoint, dirty, raw, end, stop, scene=None)
        self.database.finish_index(connection, job)

    def commit_window(self, connection, job, checkpoint, dirty, raw, end, stop, scene=None):
        self._check_stop(stop)
        observed = []
        for track in dirty.values():
            row = evidence(track)
            if row.best is not None:
                row.best.key = crop_key(job["id"], row.key)
            observed.append(row)
        confirmed = {t.track_id: t for t in checkpoint.tracker.tracks()}
        confirmed.update(dirty)
        metadata = checkpoint.aggregate(confirmed, end)
        metadata.update(detect_fps=self.settings.sample_fps, detector=self.detector.identity)
        checkpoint.sequence += 1
        vector = scene.vector() if scene else None
        window = Window(checkpoint.sequence, checkpoint.window_start, end, metadata,
                        scene.encoder.key if vector else None, vector, tuple(raw))
        self._check_stop(stop)
        self.database.save_window(connection, job, window, observed, checkpoint.serialize())
        raw.clear()
        if any(t.best is not None for t in observed):
            self.database.evidence.flush_crops(connection, self.media)
        for track in dirty.values():
            track.best_crop = None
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
        self.queries = Queue(maxsize=1)
        self.status = {"available": False, "code": "starting", "message": "Recording worker is starting."}
        self.thread = Thread(target=self.run, name="recording-worker", daemon=True)

    def start(self):
        self.thread.start()

    def close(self):
        self.stop.set()
        self.wake.set()
        self.thread.join(timeout=15)

    def query(self, action):
        """Serialize reference detection and embedding with the import CUDA work."""
        self.require_ready()
        future = Future()
        try:
            self.queries.put_nowait((future, action))
            self.wake.set()
            return future.result(timeout=30)
        except (Full, TimeoutError) as exc:
            future.cancel()
            raise CapabilityError("worker_busy", "The GPU worker is busy. Try again shortly.") from exc

    def service_query(self):
        try:
            future, action = self.queries.get_nowait()
        except Empty:
            return
        try:
            if future.set_running_or_notify_cancel():
                self.require_ready()
                future.set_result(action())
        except Exception as exc:
            future.set_exception(exc)
        finally:
            self.queries.task_done()

    def run(self):
        try:
            self.configure()
            self.database.initialize()
            with self.database.own_runtime() as connection:
                self.database.evidence.flush_crops(connection, self.indexer.media)
                self.database.recover(connection)
                self.status = {"available": True}
                self.started.set()
                while not self.stop.is_set():
                    self.wake.clear()
                    self.service_query()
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
            self.service_query()
            self.started.set()

    def process_claim(self, connection, job):
        try:
            self.database.evidence.flush_crops(connection, self.indexer.media)
            self.indexer.index(connection, job, self.stop, self.service_query)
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
                self.service_query()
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

    def accept(self, source, source_key: str, recorded_start: datetime | None, filename=None):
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
            stat = self.media.resolve(key).stat()
            recording = {
                "bytes": stat.st_size, "mtime": stat.st_mtime, "fps": info.fps,
                "width": info.width, "height": info.height,
                "id": recording_id, "source_key": source_key, "filename": filename, "storage_key": key,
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
        try:
            indexer.scene = load_scene(settings)
        except Exception as exc:
            log.exception("Scene encoder could not be initialized")
            raise CapabilityError("scene_unavailable", "Check the local Cosmos model and dependencies.") from exc

    return IngestionService(settings, database, media, RecordingWorker(database, indexer, configure, identity))
