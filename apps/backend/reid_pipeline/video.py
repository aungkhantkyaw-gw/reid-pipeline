from dataclasses import dataclass
from threading import Event
import os
from pathlib import Path
from typing import Any, Iterator

import av
import numpy as np
from av.bitstream import BitStreamFilterContext

from .media import InvalidMedia
from .recording_decode import recording_frames


CODECS = {
    "h264": "H264",
    "hevc": "HEVC",
    "mpeg4": "MPEG4",
    "mpeg2video": "MPEG2",
    "mpeg1video": "MPEG1",
    "vp8": "VP8",
    "vp9": "VP9",
    "av1": "AV1",
    "vc1": "VC1",
}
ANNEX_B = {"h264": "h264_mp4toannexb", "hevc": "hevc_mp4toannexb"}
START_CODES = (b"\x00\x00\x00\x01", b"\x00\x00\x01")
FILE_OPTIONS = {"protocol_whitelist": "file", "format_whitelist": "mov,matroska,avi,mpegts,mpeg"}


class VideoError(RuntimeError):
    pass


class CapabilityError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class VideoInfo:
    codec: str
    duration_sec: float | None
    width: int = 0
    height: int = 0
    fps: float | None = None


@dataclass(frozen=True)
class Frame:
    pts: int
    offset_sec: float
    rgb: Any  # owned CHW RGB uint8 tensor


def probe_video(path: Path) -> VideoInfo:
    try:
        with av.open(str(path), options=FILE_OPTIONS) as container:
            if not container.streams.video:
                raise InvalidMedia("The recording must contain a video stream.")
            stream = container.streams.video[0]
            codec = stream.codec_context.name
            if codec not in CODECS:
                raise InvalidMedia("The recording's video codec is unsupported by the CUDA decoder.")
            if not stream.time_base or stream.time_base <= 0:
                raise InvalidMedia("The recording lacks a usable video time base.")
            duration = stream.duration
            seconds = float(duration * stream.time_base) if duration and duration > 0 else None
            return VideoInfo(codec, seconds, stream.width, stream.height,
                             float(stream.average_rate) if stream.average_rate else None)
    except av.FFmpegError as exc:
        raise InvalidMedia("The upload could not be opened as a recording.") from exc


def load_cuda(gpu: int):
    try:
        import torch

        if not torch.cuda.is_available() or gpu >= torch.cuda.device_count():
            raise CapabilityError("cuda_unavailable", "The configured CUDA GPU is unavailable.")
        torch.cuda.set_device(gpu)
        return torch
    except (ImportError, OSError, RuntimeError) as exc:
        if isinstance(exc, CapabilityError):
            raise
        raise CapabilityError("cuda_unavailable", "The configured CUDA runtime is unavailable.") from exc


class Nvdec:
    def __init__(self, gpu: int):
        self.gpu = gpu
        self.dll_paths = []

    def initialize(self, torch):
        self.torch = torch
        if os.name == "nt":
            configured = os.environ.get("CUDA_PATH")
            candidates = [Path(torch.__file__).parent / "lib"]
            if configured:
                candidates.insert(0, Path(configured) / "bin")
            self.dll_paths = [os.add_dll_directory(str(path)) for path in candidates if path.is_dir()]
        try:
            import PyNvVideoCodec
        except (ImportError, OSError, RuntimeError) as exc:
            raise CapabilityError("nvdec_unavailable", "The NVDEC runtime could not be loaded.") from exc
        self.native = PyNvVideoCodec

    def frames(self, path: Path, seek_before: float | None = None) -> Iterator[Frame]:
        try:
            with av.open(str(path), options=FILE_OPTIONS) as container:
                if not container.streams.video:
                    raise VideoError("The managed recording no longer has a video stream.")
                stream = container.streams.video[0]
                stream.thread_type = "NONE"
                time_base = stream.time_base
                if not time_base or time_base <= 0:
                    raise VideoError("The recording has no reliable frame clock.")
                codec = stream.codec_context.name
                native_codec = CODECS.get(codec)
                if native_codec is None:
                    raise VideoError("The managed recording's video codec is unsupported.")
                decoder = self.native.CreateDecoder(
                    gpuid=self.gpu,
                    codec=getattr(self.native.cudaVideoCodec, native_codec),
                    usedevicememory=True,
                    outputColorType=self.native.OutputColorType.RGBP,
                )
                yield from self.display_frames(container, stream, decoder, seek_before)
        except (av.FFmpegError, OSError, RuntimeError) as exc:
            if isinstance(exc, VideoError):
                raise
            raise VideoError("The CUDA decoder could not read the recording.") from exc

    def display_frames(self, container, stream, decoder, seek_before):
        codec = stream.codec_context.name
        extra = bytes(stream.codec_context.extradata or b"")
        filter_name = ANNEX_B.get(codec)
        converter = BitStreamFilterContext(filter_name, in_stream=stream) if filter_name and extra[:1] == b"\x01" else None
        parameter_sets = extra if extra.startswith(START_CODES) else b""

        def decode_packet(packet):
            nonlocal parameter_sets
            filtered = converter.filter(packet) if converter else (packet,)
            for item in filtered:
                payload = bytes(item)
                if not payload:
                    continue
                buffer = np.frombuffer(parameter_sets + payload, dtype=np.uint8)
                parameter_sets = b""
                packet_data = self.native.PacketData()
                packet_data.bsl = buffer.size
                packet_data.bsl_data = buffer.ctypes.data
                if item.pts is not None:
                    packet_data.pts = item.pts
                yield from decoder.Decode(packet_data)

        duration = float(stream.duration * stream.time_base) if stream.duration and stream.duration > 0 else None
        for decoded, seconds, _ in recording_frames(
            container, stream, decoder, decode_packet, Event(), float(stream.average_rate or 30),
            seek_before, self.native.PacketData(), require_timestamps=True, recording_duration=duration,
        ):
            pixels = self.torch.from_dlpack(decoded)
            if not pixels.is_cuda or pixels.ndim != 3 or pixels.shape[0] != 3 or pixels.dtype != self.torch.uint8:
                raise VideoError("The decoder did not return planar RGB CUDA frames.")
            self.torch.cuda.synchronize(pixels.device)
            yield Frame(decoded.getPTS(), seconds, pixels.clone())
