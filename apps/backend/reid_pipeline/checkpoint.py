from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import math

from .tracking import Tracker, Track
from .video import Frame, VideoError


CHECKPOINT_VERSION = 1


def occurrence_time(recorded_start: datetime | None, offset_sec: float) -> datetime | None:
    if offset_sec < 0 or not math.isfinite(offset_sec):
        raise ValueError("The recording offset must be finite and non-negative.")
    if recorded_start is None:
        return None
    if recorded_start.utcoffset() is None:
        raise ValueError("The recording start must include a time zone.")
    return recorded_start.astimezone(timezone.utc) + timedelta(seconds=offset_sec)


@dataclass
class Checkpoint:
    tracker: Tracker = field(default_factory=Tracker)
    sequence: int = 0
    window_start: float = 0.0
    sample_ordinal: int = 0
    next_sample: int = 0
    pts: int | None = None
    offset: float | None = None
    samples: list[dict] = field(default_factory=list)

    @classmethod
    def restore(cls, value: dict | None):
        if not value:
            return cls()
        if value.get("version") != CHECKPOINT_VERSION:
            raise VideoError("The recording checkpoint version is unavailable.")
        return cls(
            tracker=Tracker.restore(value["tracker"]), sequence=value["sequence"],
            window_start=value["window_start"], sample_ordinal=value["sample_ordinal"],
            next_sample=value["next_sample"], pts=value["pts"], offset=value["offset"],
            samples=value["overlap_frames"],
        )

    def accept_sample(self, frame: Frame, fps: float, observed: list[Track]):
        self.sample_ordinal += 1
        self.pts, self.offset = frame.pts, frame.offset_sec
        self.next_sample = math.floor(frame.offset_sec * fps + 1e-8) + 1
        self.samples.append({
            "sample": self.sample_ordinal, "pts": frame.pts, "offset_sec": frame.offset_sec,
            "tracks": [track.key for track in observed],
        })

    def advance_window(self, stride_sec: float):
        self.sequence += 1
        self.window_start += stride_sec
        self.samples = [sample for sample in self.samples if sample["offset_sec"] >= self.window_start]

    def serialize(self):
        return {
            "version": CHECKPOINT_VERSION, "sequence": self.sequence,
            "window_start": self.window_start, "sample_ordinal": self.sample_ordinal,
            "next_sample": self.next_sample, "pts": self.pts, "offset": self.offset,
            "overlap_frames": self.samples, "tracker": self.tracker.snapshot(),
        }


def locate_boundary(frames, checkpoint: Checkpoint):
    for frame in frames:
        if frame.pts == checkpoint.pts and math.isclose(frame.offset_sec, checkpoint.offset, abs_tol=1e-7):
            return
        if frame.offset_sec > checkpoint.offset + 1e-7:
            break
    raise VideoError("Decoded frames could not be aligned with the saved checkpoint.")


def resume_frames(decoder, path, checkpoint: Checkpoint):
    if checkpoint.pts is None:
        yield from decoder.frames(path)
        return

    for seek_before in (checkpoint.offset, None):
        iterator = decoder.frames(path, seek_before)
        try:
            locate_boundary(iterator, checkpoint)
        except VideoError:
            iterator.close()
            if seek_before is None:
                raise
        else:
            try:
                yield from iterator
            finally:
                iterator.close()
            return
