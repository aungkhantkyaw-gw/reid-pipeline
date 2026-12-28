from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import math

from .tracking import Tracker
from .video import Frame, VideoError


CHECKPOINT_VERSION = 2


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
    last_push: float = 0.0
    next_emit: float | None = None
    frame_times: list[float] = field(default_factory=list)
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
            last_push=value["last_push"], next_emit=value["next_emit"], frame_times=value["frame_times"],
            pts=value["pts"], offset=value["offset"],
            samples=value["overlap_frames"],
        )

    def wants_detection(self, pts: float, fps: float) -> bool:
        # DetectStage.push treats zero as the initial unset last_push.
        if self.last_push and (pts - self.last_push) < 1.0 / fps:
            return False
        self.last_push = pts
        return True

    def accept_sample(self, frame: Frame, tracked):
        self.sample_ordinal += 1
        self.samples.append({
            "sample": self.sample_ordinal, "pts": frame.pts, "offset_sec": frame.offset_sec,
            "tracks": [d.track_id for d in tracked if d.track_id is not None],
            "zones": {str(d.track_id): sorted(d.zones) for d in tracked if d.track_id is not None and d.zones},
        })
        self.samples = self.samples[-600:]

    def push_frame(self, frame: Frame, window: float, stride: float) -> bool:
        """Persist ClipBuffer timestamps so the decoder can restore overlapping scene windows."""
        self.pts, self.offset = frame.pts, frame.offset_sec
        if self.next_emit is None:
            self.next_emit = self.offset + window
        self.frame_times.append(self.offset)
        while self.offset - self.frame_times[0] > window:
            self.frame_times.pop(0)
        del self.frame_times[:-max(8, int(window * 120))]
        self.window_start = self.frame_times[0]
        if self.offset < self.next_emit:
            return False
        self.next_emit += stride
        if self.offset >= self.next_emit:
            self.next_emit = self.offset + stride
        return len(self.frame_times) >= 8

    def aggregate(self, confirmed, end):
        # Resolve tentative detections at window close. Retain confirmations
        # across overlap even after the corresponding track retires.
        from collections import Counter

        frames, counts, zone_counts, ids = [], {}, {}, set()
        for sample in self.samples:
            if not self.window_start <= sample["offset_sec"] <= end:
                continue
            known = dict(sample.get("confirmed", {}))
            for key in sample["tracks"]:
                if key in confirmed:
                    known[str(key)] = confirmed[key].cls
            sample["confirmed"] = known
            frames.append(sample)
            ids.update(map(int, known))
            for label, count in Counter(known.values()).items():
                counts[label] = max(counts.get(label, 0), count)
            zone_hits = Counter((zone, label) for key, label in known.items()
                                for zone in sample["zones"].get(key, []))
            for (zone, label), count in zone_hits.items():
                bucket = zone_counts.setdefault(zone, {})
                bucket[label] = max(bucket.get(label, 0), count)
        dwell = {}
        for track in self.tracker.tracks():
            if track.track_id in ids:
                dwell[track.cls] = max(dwell.get(track.cls, 0.0), track.dwell)
        self.samples = frames
        return {"sample_count": len(frames), "frames": frames, "confirmed_tracks_by_class": counts,
                "classes": sorted(counts), "track_ids": sorted(ids), "zone_counts": zone_counts, "dwell": dwell}

    def serialize(self):
        return {
            "version": CHECKPOINT_VERSION, "sequence": self.sequence,
            "window_start": self.window_start, "sample_ordinal": self.sample_ordinal,
            "last_push": self.last_push, "next_emit": self.next_emit, "frame_times": self.frame_times,
            "pts": self.pts, "offset": self.offset,
            "overlap_frames": self.samples, "tracker": self.tracker.snapshot(),
        }


def locate_boundary(frames, checkpoint: Checkpoint, scene=None):
    for frame in frames:
        if scene is not None:
            scene.push(frame)
        if frame.pts == checkpoint.pts and math.isclose(frame.offset_sec, checkpoint.offset, abs_tol=1e-7):
            return
        if frame.offset_sec > checkpoint.offset + 1e-7:
            break
    raise VideoError("Decoded frames could not be aligned with the saved checkpoint.")


def resume_frames(decoder, path, checkpoint: Checkpoint, scene=None):
    if checkpoint.pts is None:
        yield from decoder.frames(path)
        return

    start = checkpoint.window_start if scene is not None else checkpoint.offset
    for seek_before in (start, None):
        if scene is not None:
            scene.frames.clear()
        iterator = decoder.frames(path, seek_before)
        try:
            locate_boundary(iterator, checkpoint, scene)
            if scene is not None and [f.offset_sec for f in scene.frames] != checkpoint.frame_times:
                raise VideoError("The scene window could not be restored.")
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
