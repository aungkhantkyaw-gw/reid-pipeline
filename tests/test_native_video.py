import json
import os
from pathlib import Path
import sys
from unittest.mock import Mock

import av
import pytest

from reid_pipeline.detector import TorchDetector, sha256_file
from reid_pipeline.video import CapabilityError, Nvdec, load_cuda, probe_video


def test_detector_defaults_match_pinned_manifest(tmp_path, monkeypatch):
    fixture = Path(__file__).parent / "fixtures/dlp01/manifest.json"
    config = json.loads(fixture.read_text(encoding="utf-8"))
    assert (config.pop("input_height"), config.pop("min_score")) == (640, 0.35)
    config["labels"] = str(fixture.parent / config["labels"])
    artifact = tmp_path / config["artifact"]
    artifact.write_bytes(b"test detector")
    config["sha256"] = sha256_file(artifact)
    manifest = tmp_path / "manifest.json"
    monkeypatch.setitem(sys.modules, "torchvision", Mock())
    for overrides, expected in [({}, (640, 0.35)), ({"input_height": 512, "min_score": 0.5}, (512, 0.5))]:
        manifest.write_text(json.dumps(config | overrides), encoding="utf-8")
        detector = TorchDetector(manifest, 0)
        detector.initialize(Mock())
        assert (detector.height, detector.min_score) == expected
        assert (detector.identity["input_height"], detector.identity["min_score"]) == expected


@pytest.fixture
def cuda():
    try:
        return load_cuda(0)
    except CapabilityError as exc:
        pytest.skip(str(exc))


@pytest.mark.integration
def test_TC4_nvdec_orders_display_frames_with_a_file_relative_clock(cuda, recording):
    with av.open(str(recording)) as source:
        stream = source.streams.video[0]
        packet_pts = [packet.pts for packet in source.demux(stream) if packet.pts is not None]
        assert stream.start_time > 0
        assert packet_pts != sorted(packet_pts)
    assert probe_video(recording).codec == "h264"
    decoder = Nvdec(0)
    decoder.initialize(cuda)
    frames = list(decoder.frames(recording))
    assert [frame.offset_sec for frame in frames] == pytest.approx([index / 4 for index in range(8)])
    assert [frame.pts for frame in frames] == sorted(packet_pts)
    assert all(frame.rgb.is_cuda and tuple(frame.rgb.shape) == (3, 64, 64) for frame in frames)


@pytest.mark.integration
def test_TC10_detector_applies_pinned_contract_to_a_sampled_cuda_frame(cuda):
    manifest = os.environ.get("REID_TEST_DETECTOR_MANIFEST")
    fixture = os.environ.get("REID_TEST_DETECTOR_RECORDING")
    if not manifest or not fixture:
        pytest.skip("Set the pinned detector manifest and a recording containing a detectable object.")
    decoder = Nvdec(0)
    decoder.initialize(cuda)
    detector = TorchDetector(Path(manifest), 0)
    detector.initialize(cuda)
    frames = decoder.frames(Path(fixture))
    try:
        observations = detector.detect(next(frames).rgb)
    finally:
        frames.close()
    assert observations
    for detection in observations:
        x1, y1, x2, y2 = detection.box
        assert detection.label in detector.labels
        assert detector.min_score <= detection.score <= 1
        assert 0 <= x1 < x2 <= 1
        assert 0 <= y1 < y2 <= 1
