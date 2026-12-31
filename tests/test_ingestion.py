from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event
from uuid import uuid4

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from reid_pipeline.api import create_app
from reid_pipeline.checkpoint import occurrence_time
from reid_pipeline.config import Settings
from reid_pipeline.detector import Detection
from reid_pipeline.ingest import Indexer, IngestionService, RecordingWorker
from reid_pipeline.media import MediaStore
from reid_pipeline.video import Frame, load_cuda


class Rgb:
    """In-memory CHW pixels that exercise the real coordinate and JPEG path."""

    def __init__(self, value):
        self.value = value
        self.shape = value.shape

    def __getitem__(self, index):
        return Rgb(self.value[index])

    def permute(self, *axes):
        return Rgb(self.value.transpose(axes))

    def contiguous(self):
        return Rgb(np.ascontiguousarray(self.value))

    def to(self, device):
        assert device == "cpu"
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class FiniteFrames:
    def __init__(self, count):
        self.count = count

    def frames(self, _path, seek_before=None):
        pixels = Rgb(np.full((3, 80, 120), 42, dtype=np.uint8))
        for index in range(self.count):
            offset = index * 0.5
            if seek_before is None or offset >= seek_before:
                yield Frame(index * 500, offset, pixels)


class RecordedDetections:
    identity = {"fixture": "scripted-observations"}

    def __init__(self, observations, fail_on=None):
        self.observations = observations
        self.fail_on = fail_on
        self.samples = 0

    def detect(self, _pixels):
        self.samples += 1
        if self.samples == self.fail_on:
            raise RuntimeError("Detector fixture failed.")
        return self.observations.get(self.samples, [])


def service(database, tmp_path, decoder, detector, configure, *, window_sec=1.5, stride_sec=1.0,
            store_raw_detections=False):
    settings = Settings("unused-by-injected-database", tmp_path / "media", window_sec=window_sec,
                        stride_sec=stride_sec, store_raw_detections=store_raw_detections)
    media = MediaStore(settings.media_root)
    indexer = Indexer(settings, database, media, decoder, detector)
    worker = RecordingWorker(database, indexer, configure)
    return IngestionService(settings, database, media, worker)


def seed_job(ingestion, database, recording: Path):
    record_id, job_id = uuid4(), uuid4()
    with recording.open("rb") as stream:
        with ingestion.media.stage_recording(stream, 1024 * 1024) as staged:
            key = ingestion.media.promote_recording(staged, record_id)
            identity = staged.content_identity
    database.register(
        {
            "id": record_id, "source_key": "west",
            "storage_key": key, "content_identity": identity,
            "recorded_start": datetime(2026, 12, 21, 14, tzinfo=timezone.utc), "duration_sec": None,
        },
        job_id,
        ingestion.worker.indexer.identity(),
    )
    return job_id


@pytest.mark.integration
def test_TC3_cuda_refusal_creates_no_local_job(database, tmp_path, recording):
    ingestion = service(database, tmp_path, FiniteFrames(0), RecordedDetections({}), lambda: load_cuda(99999))
    with TestClient(create_app(ingestion), base_url="http://127.0.0.1:8080", client=("127.0.0.1", 10000)) as client:
        assert ingestion.worker.started.wait(20)
        with recording.open("rb") as stream:
            response = client.post("/v1/imports", files={"file": ("recording.mp4", stream)}, data={"source_key": "lobby"})
        assert response.status_code == 503
        assert response.json()["code"] == "cuda_unavailable"
        assert client.get("/v1/imports").json() == {"jobs": []}
        assert not list(ingestion.media.staging.iterdir())


@pytest.mark.integration
def test_TC5_failed_detection_leaves_last_contiguous_receipt(database, tmp_path):
    media_file = tmp_path / "stable.input"
    media_file.write_bytes(b"fixture read by the scripted decoder")
    ingestion = service(
        database, tmp_path, FiniteFrames(10), RecordedDetections({}, fail_on=9), lambda: None,
        window_sec=3.5, stride_sec=3.0,
    )
    job_id = seed_job(ingestion, database, media_file)
    with database.own_runtime() as connection:
        job = database.claim(connection)
        ingestion.worker.process_claim(connection, job)
        job_status = database.progress(job_id)[0]
        windows = connection.execute(
            "SELECT window_sequence, detection_metadata FROM clip_vectors v JOIN clip_cv c ON c.clip_id=v.id WHERE v.run_id=%s", (job_id,),
        ).fetchall()
    assert job_status["state"] == "incomplete"
    assert job_status["failure"]["code"] == "recording_index_failed"
    assert job_status["last_committed_offset"] == 3.5
    assert len(windows) == 1
    assert windows[0]["window_sequence"] == 1
    assert windows[0]["detection_metadata"]["sample_count"] == 8


@pytest.mark.integration
def test_raw_detections_survive_overlap_retry_and_tail_once(database, tmp_path, recording):
    person = Detection("person", 0.9, (0.25, 0.25, 0.75, 0.75))
    untracked = Detection("car", 0.4, (0.0, 0.1, 0.2, 0.3))
    # Two calls after the first checkpoint (one success and one failure) are replayed.
    detector = RecordedDetections({i: [person, untracked] for i in range(1, 18)}, fail_on=10)
    detector.identity = {"artifact": "test-detector"}
    ingestion = service(database, tmp_path, FiniteFrames(15), detector, lambda: None,
                        window_sec=3.5, stride_sec=2, store_raw_detections=True)
    job_id = seed_job(ingestion, database, recording)
    with database.own_runtime() as connection:
        job = database.claim(connection)
        assert job["pipeline_identity"]["store_raw_detections"] is True
        ingestion.worker.process_claim(connection, job)
        assert connection.execute("SELECT count(*) AS n FROM detections").fetchone()["n"] == 16
        assert database.retry(job_id)
        ingestion.worker.indexer.index(connection, database.claim(connection), Event())
        rows = connection.execute(
            "SELECT * FROM detections WHERE run_id=%s ORDER BY frame_ts, class", (job_id,)
        ).fetchall()
        assert connection.execute("SELECT count(*) AS n FROM clip_cv").fetchone()["n"] == 3
    assert len(rows) == 30
    for i, (car, tracked) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
        assert car["track_key"] is None
        assert tracked["track_key"] == 1
        assert car["wall_ts"] == tracked["wall_ts"]
        for row, observation in ((car, untracked), (tracked, person)):
            assert row["stream_id"] == "west" and row["model_id"] == "test-detector"
            assert row["frame_ts"] == i * 0.5
            assert row["recorded_at"] == job["recorded_start"] + timedelta(seconds=i * 0.5)
            assert row["class"] == observation.label
            assert row["score"] == pytest.approx(observation.score)
            assert row["bbox"] == pytest.approx(observation.box)


@pytest.mark.integration
def test_raw_write_error_keeps_clip_and_tracks(database, tmp_path, recording, caplog):
    person = Detection("person", 0.9, (0.25, 0.25, 0.75, 0.75))
    detector = RecordedDetections({1: [person], 2: [person]})
    ingestion = service(database, tmp_path, FiniteFrames(2), detector, lambda: None, store_raw_detections=True)
    seed_job(ingestion, database, recording)
    with database.own_runtime() as connection:
        connection.execute("ALTER TABLE detections ADD CHECK (frame_ts = 0)")
        ingestion.worker.indexer.index(connection, database.claim(connection), Event())
        assert connection.execute("SELECT count(*) AS n FROM detections").fetchone()["n"] == 0
        assert connection.execute("SELECT count(*) AS n FROM clip_cv").fetchone()["n"] == 1
        assert connection.execute("SELECT count(*) AS n FROM tracks").fetchone()["n"] == 1
    assert "Could not write raw detections" in caplog.text


@pytest.mark.integration
def test_TC6_retired_track_retains_largest_source_crop_and_offset(database, tmp_path):
    media_file = tmp_path / "stable.input"
    media_file.write_bytes(b"fixture read by the scripted decoder")
    detector = RecordedDetections({
        1: [Detection("person", 0.9, (0.25, 0.25, 0.75, 0.75))],
        2: [Detection("person", 0.9, (0.125, 0.125, 0.875, 0.875))],
    })
    ingestion = service(database, tmp_path, FiniteFrames(15), detector, lambda: None, window_sec=7, stride_sec=6)
    assert "store_raw_detections" not in ingestion.worker.indexer.identity()
    job_id = seed_job(ingestion, database, media_file)
    with database.own_runtime() as connection:
        job = database.claim(connection)
        ingestion.worker.process_claim(connection, job)
        assert connection.execute("SELECT count(*) AS n FROM detections").fetchone()["n"] == 0
        crops = connection.execute(
            """SELECT crop_path AS snapshot_key, area_pixels, crop_px AS height_px, media_ts AS media_offset_sec,
                      crop_revision AS current_crop_revision FROM track_appearance WHERE run_id=%s""",
            (job_id,),
        ).fetchall()
        checkpoint = connection.execute(
            "SELECT resume_state AS state FROM recording_imports WHERE id=%s", (job_id,)
        ).fetchone()["state"]
    assert not checkpoint["tracker"]["tracks"]
    assert len(crops) == 1
    crop = crops[0]
    assert crop["current_crop_revision"] == 1
    assert crop["area_pixels"] == 90 * 60
    assert crop["height_px"] == 60
    assert crop["media_offset_sec"] == 0.5
    with Image.open(ingestion.media.resolve(crop["snapshot_key"])) as image:
        assert image.size == (90, 60)
    progress = database.progress(job_id)[0]
    assert progress["state"] == "embedding"
    assert progress["recording_indexed"]
    assert progress["counts"] == {"pending": 1, "searchable": 0, "failed": 0, "skipped": 0}


def test_TC7_actual_recording_time_and_original_offset():
    local_start = datetime(2026, 12, 21, 14, tzinfo=timezone(timedelta(hours=1)))
    crop_offset = 12.0
    instant = occurrence_time(local_start, crop_offset)
    assert instant.astimezone(local_start.tzinfo).isoformat() == "2026-12-21T14:00:12+01:00"
    assert instant - local_start == timedelta(seconds=crop_offset)
    assert occurrence_time(None, crop_offset) is None


@pytest.mark.integration
def test_TC11_admitted_recording_and_job_use_project_owned_state(database, tmp_path, recording):
    ingestion = service(database, tmp_path, FiniteFrames(4), RecordedDetections({}), lambda: None)
    with TestClient(create_app(ingestion), base_url="http://127.0.0.1:8080", client=("127.0.0.1", 10000)) as client:
        assert ingestion.worker.started.wait(10)
        with recording.open("rb") as stream:
            response = client.post(
                "/v1/imports", files={"file": ("recording.mp4", stream)},
                data={"source_key": "west", "recorded_start": "2026-12-21T14:00:00+01:00"},
            )
        assert response.status_code == 202, response.text
        accepted = response.json()
        job = client.get("/v1/imports/" + accepted["job_id"]).json()
        assert job["source_key"] == "west"
        assert job["recorded_start"].startswith("2026-12-21T13:00:00")
    with database.connect() as connection:
        owned = connection.execute(
            "SELECT url AS storage_key FROM stream_runs WHERE recording_id=%s", (accepted["recording_id"],)
        ).fetchone()
    assert ingestion.media.resolve(owned["storage_key"]).read_bytes() == recording.read_bytes()
