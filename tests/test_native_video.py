import os
from pathlib import Path

import av
import pytest

from reid_pipeline.detector import TorchDetector
from reid_pipeline.video import CapabilityError, Nvdec, load_cuda, probe_video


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
