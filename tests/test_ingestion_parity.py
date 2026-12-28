"""Recorded-file contracts from Semantic VA d7606aa, independent of CUDA."""
import json
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from reid_pipeline.checkpoint import Checkpoint
from reid_pipeline.detector import Detection, TorchDetector, detector_input_width
from reid_pipeline.media import MediaStore
from reid_pipeline.reid import CONTRACTS, IdentityInput, prepare_inputs
from reid_pipeline.tracking import Tracker, Zone, evidence
from reid_pipeline.video import Frame, VideoError
from test_identity_outcomes import indexed_job, selected_crop
from test_ingestion import Rgb


def sample(tracker, index, box, confidence=.9, zones=()):
    frame = Frame(index, index / 2, Rgb(np.full((3, 100, 100), index, dtype=np.uint8)))
    return tracker.update_frame([Detection("person", confidence, box)], frame, zones)[0]


def test_confirmed_height_beats_area_and_ties_keep_the_first_pixels():
    tracker = Tracker()
    first = sample(tracker, 0, (0, 0, .9, .9))
    assert not first.confirmed and first.track.best_crop is None
    track = sample(tracker, 1, (0, 0, .8, .6), confidence=.4).track
    assert track.confirmed and track.best_px == 60
    # This smaller-area sighting has greater source height and truncated corners.
    sample(tracker, 2, (.101, .101, .609, .809))
    sample(tracker, 3, (.01, .101, .85, .809))
    sample(tracker, 4, (.01, .101, .92, .79))
    assert track.best_px == 71 and track.best_pts == 1
    assert track.best_crop.shape == (3, 70, 50)
    assert np.all(track.best_crop == 2)
    crop = evidence(track).best
    assert (crop.height_px, crop.area_pixels) == (71, 3500)
    with Image.open(BytesIO(crop.jpeg)) as image:
        assert image.size == (50, 70)


def test_minimum_crop_size_and_checkpoint_restore_preserve_selection():
    tracker = Tracker()
    box = (.01, .01, .04, .9)
    sample(tracker, 0, box)
    track = sample(tracker, 1, box).track
    assert track.confirmed and track.best_crop is None
    sample(tracker, 2, (.01, .01, .05, .9))
    assert track.best_px == 89
    restored = Tracker.restore(json.loads(json.dumps(tracker.snapshot())))
    same = sample(restored, 3, (.01, .01, .06, .9)).track
    assert same.track_id == track.track_id and same.hits == 4
    assert same.best_crop is None and same.best_pts == 1
    assert sample(restored, 4, (.5, .5, .9, .9)).track_id == 2
    with pytest.raises(VideoError):
        Checkpoint.restore({"version": 1})


def test_sample_clock_window_maxima_and_zone_counts():
    clock = Checkpoint()
    stamps = [0, .04, .5, .56, 1., 1.08]
    assert [s for s in stamps if clock.wants_detection(s, 2)] == [0, .04, .56, 1.08]
    cp = Checkpoint()
    zone = Zone("door", [(0, 0), (1, 0), (1, 1), (0, 1)])
    for i in range(8):
        box = (0, 0, .3, .8) if i < 4 else (.6, 0, .9, .8)
        det = sample(cp.tracker, i, box, zones=[zone])
        frame = Frame(i, i / 2, None)
        cp.accept_sample(frame, [det])
        assert cp.push_frame(frame, 3.5, 2) == (i == 7)
    result = cp.aggregate({t.track_id: t for t in cp.tracker.tracks()}, 3.5)
    assert result["confirmed_tracks_by_class"] == {"person": 1}
    assert result["track_ids"] == [1, 2]
    assert result["zone_counts"] == {"door": {"person": 1}}
    assert result["dwell"] == {"person": 1.5}
    assert result["frames"][0]["confirmed"] == {"1": "person"}


def test_allowed_classes_and_direct_person_resize():
    assert detector_input_width(1920, 1080, 640) == 1138
    detector = TorchDetector(None, 0)
    detector.labels = ["person", "dog", "motorcycle", "bicycle", "car", "truck", "bus"]
    out = detector._observations([(0, 0, 1, 1)] * 7, [.8] * 7, list(range(7)))
    assert [d.label for d in out] == ["person", "motorcycle", "bicycle", "car", "truck", "bus"]
    photo = Image.new("RGB", (42, 11), (30, 40, 50))
    data = prepare_inputs([IdentityInput(1, "person", photo)], CONTRACTS["person"][1])
    assert data.shape == (1, 3, 384, 128)
    assert np.all(data == np.asarray([30, 40, 50])[None, :, None, None])


@pytest.mark.integration
def test_persist_height_even_when_area_decreases(database, tmp_path):
    media = MediaStore(tmp_path)
    with database.connect() as conn:
        job, _ = indexed_job(database, conn, media, [(1, "person", 1, (100, 50))])
        with conn.transaction():
            for index, size in enumerate([(30, 60), (120, 60), (200, 59)], 2):
                current = selected_crop(job, media, 1, "person", index, size)
                database.evidence.publish(conn, job, [current])
        rows = conn.execute("SELECT height_px, area_pixels, media_offset_sec FROM track_crop ORDER BY revision").fetchall()
        assert [(r["height_px"], r["area_pixels"], r["media_offset_sec"]) for r in rows] == [
            (50, 5000, 1), (60, 1800, 2),
        ]
