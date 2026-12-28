from datetime import datetime, timedelta, timezone
from io import BytesIO
from threading import current_thread
from types import SimpleNamespace
import time
from uuid import uuid4

import av
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from reid_pipeline.api import create_app
from reid_pipeline.detector import Detection
from reid_pipeline.identity_work import IdentityIndexer
from reid_pipeline.match_media import excerpt
from reid_pipeline.search import Search, SearchError, SearchRequest, candidates_for, decode_photo
from test_identity_outcomes import StoredCropEncoder
from test_ingestion import FiniteFrames, RecordedDetections, service


def photo():
    stream = BytesIO()
    Image.new("RGB", (120, 80), "navy").save(stream, "PNG")
    return stream.getvalue()


BOXES = [Detection("person", .9, (0, 0, .5, 1)), Detection("bus", .9, (.5, 0, 1, 1))]


class Detector(RecordedDetections):
    def detect_photo(self, image):
        assert current_thread().name == "recording-worker"
        assert image.mode == "RGB"
        return BOXES


class Encoder(StoredCropEncoder):
    status = {"available": True}

    def vectorize(self, inputs, stop):
        assert current_thread().name == "recording-worker"
        return super().vectorize(inputs, stop)


def search_service(database, tmp_path):
    ingestion = service(database, tmp_path, FiniteFrames(4), Detector({1: BOXES, 2: BOXES}), lambda: None)
    ingestion.worker.identity = IdentityIndexer(database, ingestion.media, Encoder())
    return ingestion


def test_reference_validation_and_expiry():
    with pytest.raises(SearchError, match="JPEG"):
        decode_photo(b"invalid")
    image = decode_photo(photo())
    assert candidates_for(image, [
        Detection("dog", .99, (0, 0, 1, 1)),
        Detection("person", .9, (0, 0, 0, 1)),
        Detection("truck", .9, (-1, 0, .7, 2)),
    ]) == [{"id": 0, "class": "truck", "box": [0, 0, .7, 1]}]
    worker = SimpleNamespace(query=lambda action: action(),
                             indexer=SimpleNamespace(detector=SimpleNamespace(detect_photo=lambda _: [])))
    search = Search(SimpleNamespace(worker=worker, database=None, media=None))
    assert search.upload(photo())["reference_id"] is None
    key = search._remember(search.references, object(), datetime.now(timezone.utc) - timedelta(seconds=1), 4)
    with pytest.raises(SearchError, match="expired"):
        search.preview(key)
    with pytest.raises(ValueError):
        SearchRequest(reference_id=uuid4(), candidate_id=0, since="2026-01-01T00:00:00Z", until="2025-01-01T00:00:00Z")


def test_playback_uses_relative_frame_time(recording):
    with av.open(BytesIO(excerpt(recording, 1.0))) as video:
        frames = list(video.decode(video=0))
        assert frames[0].time == 0
        assert frames[4].time == pytest.approx(1.0)


@pytest.mark.integration
def test_isolated_import_search_and_media(database, tmp_path, recording):
    ingestion = search_service(database, tmp_path)
    with TestClient(create_app(ingestion), base_url="http://127.0.0.1:8080", client=("127.0.0.1", 10000)) as client:
        assert ingestion.worker.started.wait(10)
        assert client.get("/v1/capabilities").json()["ranking_modes"] == ["similarity"]

        def import_recording(source):
            ingestion.worker.indexer.detector.samples = 0
            with recording.open("rb") as stream:
                accepted = client.post("/v1/imports", files={"file": ("sample.mp4", stream)},
                                       data={"source_key": source, "recorded_start": "2026-01-01T12:00:00+02:00"})
            assert accepted.status_code == 202
            for _ in range(100):
                job = client.get("/v1/imports/" + accepted.json()["job_id"]).json()
                if job["state"] in ("complete", "incomplete"):
                    break
                time.sleep(.05)
            assert job["state"] == "complete", job
            assert job["counts"]["searchable"] == 2

        import_recording("north")
        ref = client.post("/v1/references", files={"photo": ("person.png", photo())}).json()
        assert client.get(ref["preview_url"]).content.startswith(b"\xff\xd8")
        assert [item["class"] for item in ref["candidates"]] == ["person", "bus"]
        req = {"reference_id": ref["reference_id"], "candidate_id": 0}
        assert client.post("/v1/search", json={**req, "candidate_id": 2}).status_code == 422
        assert client.post("/v1/search", json={**req, "reference_id": str(uuid4())}).status_code == 410
        assert client.post("/v1/search", json={**req, "scene_text": "red"}).status_code == 422

        def matches(**fields):
            response = client.post("/v1/search", json={**req, **fields})
            assert response.status_code == 200, response.text
            assert "storage_key" not in response.text and "snapshot_key" not in response.text
            return response.json()["matches"]

        assert matches(source_keys=[]) == matches(source_keys=["south"]) == []
        assert matches(since="2026-01-01T10:00:01Z") == []
        # The second observation confirms the track and supplies its first eligible crop.
        instant = "2026-01-01T10:00:00.500Z"
        hit, = matches(source_keys=["north"], since=instant, until=instant)
        assert hit["class"] == "person" and hit["score"] == pytest.approx(1)
        assert client.get(hit["snapshot_url"]).content.startswith(b"\xff\xd8")
        playback = client.get(hit["excerpt_url"])
        assert playback.status_code == 200 and playback.headers["content-type"] == "video/mp4"
        with av.open(BytesIO(playback.content)) as clip:
            assert hit["cue_sec"] == 0.5
            assert hit["cue_sec"] in [frame.time for frame in clip.decode(video=0)]
        vehicle, = matches(candidate_id=1)
        assert vehicle["class"] == "bus"
        with database.connect() as conn:
            # A closer match with missing media must not consume the only result slot.
            conn.execute("UPDATE identity_outcome SET vector = %s::halfvec WHERE model_family = 'person'",
                         (str([0, 1] + [0] * 2046),))
            import_recording("south")
            assert matches(top_k=1)[0]["source_key"] == "south"
            conn.execute("UPDATE recording SET storage_key = 'recordings/unavailable.video' WHERE source_key = 'south'")
            remaining, = matches(top_k=1)
            assert remaining["source_key"] == "north" and remaining["score"] == pytest.approx(0)
            conn.execute("UPDATE recording SET recorded_start = null")
            assert matches()[0]["recorded_at"] is None and matches(until=instant) == []
            conn.execute("UPDATE identity_outcome SET preprocess_version = 'other' WHERE model_family = 'vehicle'")
            assert matches(candidate_id=1) == []
            assert client.get(vehicle["snapshot_url"]).status_code == 410
            conn.execute("UPDATE track SET current_crop_revision = null WHERE object_class = 'person'")
            assert matches() == []
            assert client.get(hit["excerpt_url"]).status_code == 410
