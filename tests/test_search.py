from io import BytesIO
from threading import current_thread
import time
from uuid import uuid4

import av
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from reid_pipeline.api import create_app
from reid_pipeline.detector import Detection
from reid_pipeline.identity_work import IdentityIndexer
from reid_pipeline.match_media import PlaybackService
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


def test_reference_validation_and_order():
    with pytest.raises(SearchError, match="JPEG"):
        decode_photo(b"invalid")
    image = decode_photo(photo())
    assert candidates_for(image, [
        Detection("dog", .99, (0, 0, 1, 1)),
        Detection("person", .9, (0, 0, 0, 1)),
        Detection("truck", .9, (-1, 0, .7, 2)),
    ]) == [{"id": 0, "class": "truck", "box": [0, 0, .7, 1]}]
    assert [d["class"] for d in candidates_for(image, [
        Detection("person", .5, (0, 0, .4, 1)), Detection("truck", .95, (.5, 0, 1, 1)),
        Detection("bus", float("nan"), (0, 0, .5, 1)),
    ])] == ["truck", "person"]
    with pytest.raises(ValueError):
        SearchRequest(reference_id=uuid4(), candidate_id=0, since="2026-01-01T00:00:00Z", until="2025-01-01T00:00:00Z")


def test_playback_uses_relative_frame_time(recording, tmp_path):
    playback = PlaybackService(tmp_path / "previews")
    path = playback.get(recording, 0, 6)
    modified = path.stat().st_mtime_ns
    assert playback.get(recording, 0, 6).stat().st_mtime_ns == modified
    with av.open(str(path)) as video:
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
        portion = client.get(hit["excerpt_url"], headers={"Range": "bytes=0-15"})
        assert portion.status_code == 206 and portion.content == playback.content[:16]
        with av.open(BytesIO(playback.content)) as clip:
            assert hit["cue_sec"] == 0.5
            assert hit["cue_sec"] in [frame.time for frame in clip.decode(video=0)]
        vehicle, = matches(candidate_id=1)
        assert vehicle["class"] == "bus"
        with database.connect() as conn:
            # A closer match with missing media must not consume the only result slot.
            conn.execute("UPDATE track_reid SET embedding = %s::halfvec WHERE reid_kind = 'person'",
                         (str([0, 1] + [0] * 2046),))
            import_recording("south")
            assert matches(top_k=1)[0]["source_key"] == "south"
            conn.execute("UPDATE stream_runs SET url = 'recordings/unavailable.video' WHERE stream_id = 'south'")
            remaining, = matches(top_k=1)
            assert remaining["source_key"] == "north" and remaining["score"] == pytest.approx(0)
            conn.execute("UPDATE track_appearance SET recorded_at = null")
            assert matches()[0]["recorded_at"] is None and matches(until=instant) == []
            conn.execute("UPDATE track_reid SET preprocess_version = 'other' WHERE reid_kind = 'vehicle'")
            assert matches(candidate_id=1) == []
            assert client.get(vehicle["snapshot_url"]).status_code == 410
            conn.execute("UPDATE track_appearance SET crop_revision=crop_revision+1 WHERE class='person'")
            assert matches() == []
            assert client.get(hit["excerpt_url"]).status_code == 410


class SceneFixture:
    key = "fixture-cosmos"

    def clip(self, frames):
        assert current_thread().name == "recording-worker"
        assert len(frames) == 8
        return [0.0, 1.0] + [0.0] * 766

    def text(self, text):
        assert current_thread().name == "recording-worker"
        assert text == "street"
        return [0.0, 1.0] + [0.0] * 766


@pytest.mark.integration
def test_scene_import_source_routes_cache_and_retry(database, tmp_path, recording):
    from dataclasses import replace
    from uuid import UUID

    ingestion = search_service(database, tmp_path)
    indexer = ingestion.worker.indexer
    indexer.scene = SceneFixture()
    indexer.decoder = FiniteFrames(11)
    indexer.settings = replace(indexer.settings, window_sec=5, stride_sec=4)
    indexer.detector.fail_on = 2
    with TestClient(create_app(ingestion), base_url="http://127.0.0.1:8080", client=("127.0.0.1", 10000)) as client:
        assert ingestion.worker.started.wait(10)
        assert client.get("/v1/capabilities").json()["scene"]["available"]
        with recording.open("rb") as stream:
            job = client.post("/v1/imports", files={"file": ("cam.2026-01-01.12-00-00.12-05-00.mp4", stream)},
                              data={"source_key": "west"}).json()["job_id"]

        def wait_for(state):
            for _ in range(100):
                current = client.get("/v1/imports/" + job).json()
                if current["state"] == state:
                    return
                time.sleep(.05)
            pytest.fail(str(current))

        wait_for("incomplete")
        indexer.detector.samples = 0
        indexer.detector.fail_on = None
        assert client.post("/v1/imports/" + job + "/retry").status_code == 202
        wait_for("complete")
        assert client.post("/v1/imports/" + job + "/retry").status_code == 409
        assert sorted(p.name for p in (ingestion.media.root / "crops" / job).iterdir()) == ["1.jpg", "2.jpg"]
        with database.connect() as conn:
            assert conn.execute("SELECT model_id AS scene_model FROM clip_vectors").fetchone()["scene_model"] == SceneFixture.key
        assert client.post("/v1/stream-groups", json={"name": "yard", "members": ["west"]}).is_success
        assert client.get("/v1/stream-groups").json() == [{"name": "yard", "members": ["west"]}]
        route = "/search/reid-images"
        files = {"image": ("query.png", photo())}
        assert client.post(route, files=[*files.items(), *files.items()]).status_code == 400
        ref = client.post(route, files=files).json()
        indexer.detector.detect_photo = lambda _: pytest.fail("Detector cache missed")
        assert client.post(route, files=files).json() == ref
        preview = client.get(route + "/" + ref["id"] + "/image")
        assert preview.content.startswith(b"\xff\xd8")
        assert client.get(route + "/" + ref["id"]).json() == ref
        req = dict(reference_id=ref["id"], candidate_id=0, scene_text="street", clock="capture",
                   since="2026-01-01T12:00:00", until="2026-01-01T12:00:01", stream_groups=["yard"])
        result = client.post("/search/reid", json=req)
        assert result.is_success, result.text
        hit, = result.json()["hits"]
        assert hit["stream_id"] == "west" and hit["position"] == .5
        assert client.get("/search/reid-objects/" + hit["id"] + "/snapshot").content.startswith(b"\xff\xd8")
        assert client.get("/search/reid-objects/" + hit["id"] + "/recording").is_success
        assert client.get("/search/reid-objects/bad/snapshot").status_code == 410
        # New Search instance, no in-process references or vectors.
        ingestion.worker.identity.encoder.vectorize = lambda *_: pytest.fail("Embedding cache missed")
        restarted = Search(ingestion)
        assert restarted.preview(UUID(ref["id"])) == preview.content
        assert restarted.match(hit["id"])["snapshot_key"] == f"crops/{job}/1.jpg"
        filtered = client.post("/search/reid", json={**req, "streams": ["east"]})
        assert filtered.json() == {"hits": []}
        assert client.post("/search/reid", json={**req, "stream_groups": ["unknown"]}).status_code == 422
        assert restarted.search(SearchRequest(**req, ranking_order="scene_first"))["matches"][0]["match_id"] == hit["id"]
        with database.connect() as conn:
            conn.execute("UPDATE clip_vectors SET model_id='unrelated'")
            assert not restarted.search(SearchRequest(**req, ranking_order="scene_first"))["matches"]
            assert restarted.search(SearchRequest(**req))["matches"]
            conn.execute("UPDATE reid_query_references SET expires_at = now() - interval '1 minute'")
        assert client.get(route + "/" + ref["id"]).status_code == 410
        indexer.detector.detect_photo = lambda _: []
        assert client.post(route, files=files).json() == {"id": None, "candidates": [], "retry_height": 640}


def test_scene_fusion_preserves_uncovered_positions():
    from reid_pipeline.ranking import _reorder_rrf

    rows = [(n,) for n in range(1, 6)]
    assert _reorder_rrf(rows, {1: 0, 3: 1, 4: .9, 5: .8}) == [(3,), (2,), (1,), (4,), (5,)]


def test_scene_resume_replays_when_seek_misses_overlap():
    from reid_pipeline.checkpoint import Checkpoint, resume_frames
    from reid_pipeline.scene import SceneWindow

    class InexactSeek(FiniteFrames):
        def frames(self, path, seek_before=None):
            yield from super().frames(path, None if seek_before is None else seek_before + .5)

    decoder = InexactSeek(14)
    checkpoint = Checkpoint()
    for frame in decoder.frames(None):
        if checkpoint.push_frame(frame, 5, 4):
            break
    scene = SceneWindow(SceneFixture(), 5)
    restored = Checkpoint.restore(checkpoint.serialize())
    remaining = list(resume_frames(decoder, None, restored, scene))
    assert [f.offset_sec for f in scene.frames] == checkpoint.frame_times
    assert [f.offset_sec for f in remaining] == [5.5, 6., 6.5]
