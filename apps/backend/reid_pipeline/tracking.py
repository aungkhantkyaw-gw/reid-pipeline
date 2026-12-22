from dataclasses import dataclass, field
from io import BytesIO
import math

from PIL import Image

from .detector import Detection
from .video import Frame


REID_CLASSES = frozenset(("person", "car", "truck", "bus"))


@dataclass
class Crop:
    area_pixels: int
    offset_sec: float
    key: str | None = None
    jpeg: bytes | None = field(default=None, repr=False)


@dataclass
class Track:
    key: int
    label: str
    box: tuple[float, float, float, float]
    first_sec: float
    last_sec: float
    hits: int = 1
    misses: int = 0
    best: Crop | None = None

    @property
    def confirmed(self):
        return self.hits >= 2

    def snapshot(self):
        best = None
        if self.best is not None:
            if not self.best.key:
                raise ValueError("The checkpoint crop must be durable before serialization.")
            best = {"area_pixels": self.best.area_pixels, "offset_sec": self.best.offset_sec, "key": self.best.key}
        return {
            "key": self.key, "label": self.label, "box": list(self.box),
            "first_sec": self.first_sec, "last_sec": self.last_sec,
            "hits": self.hits, "misses": self.misses, "best": best,
        }

    @classmethod
    def restore(cls, state):
        return cls(
            key=state["key"], label=state["label"], box=tuple(state["box"]),
            first_sec=state["first_sec"], last_sec=state["last_sec"],
            hits=state["hits"], misses=state["misses"], best=Crop(**state["best"]) if state["best"] else None,
        )


def overlap(left, right) -> float:
    x1, y1, x2, y2 = left
    a1, b1, a2, b2 = right
    intersection = max(0.0, min(x2, a2) - max(x1, a1)) * max(0.0, min(y2, b2) - max(y1, b1))
    union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - intersection
    return intersection / union if union > 0 else 0.0


def retain_largest_crop(track: Track, frame: Frame) -> None:
    _, height, width = frame.rgb.shape
    x1, y1, x2, y2 = track.box
    left, top = max(0, math.floor(x1 * width)), max(0, math.floor(y1 * height))
    right, bottom = min(width, math.ceil(x2 * width)), min(height, math.ceil(y2 * height))
    if right <= left or bottom <= top:
        return
    area = (right - left) * (bottom - top)
    if track.best is not None and area <= track.best.area_pixels:
        return
    pixels = frame.rgb[:, top:bottom, left:right].permute(1, 2, 0).contiguous().cpu().numpy()
    with BytesIO() as output:
        Image.fromarray(pixels).save(output, format="JPEG", quality=92)
        track.best = Crop(area, frame.offset_sec, jpeg=output.getvalue())


class Tracker:
    """Class-aware association with lower-score observations used only for recovery."""

    def __init__(self, active=(), next_key=1, max_misses=10):
        self.active = {track.key: track for track in active}
        self.next_key = next_key
        self.max_misses = max_misses

    @classmethod
    def restore(cls, state):
        return cls((Track.restore(value) for value in state["tracks"]), state["next_key"])

    def snapshot(self):
        return {"next_key": self.next_key, "tracks": [track.snapshot() for track in self.active.values()]}

    def update(self, detections: list[Detection], frame: Frame) -> list[Track]:
        high = [detection for detection in detections if detection.score >= 0.6]
        low = [detection for detection in detections if detection.score < 0.6]
        available = set(self.active)
        observed, unmatched_high = self._associate(high, available, frame.offset_sec)
        recovered, _ = self._associate(low, available, frame.offset_sec)
        observed.extend(recovered)
        for detection in unmatched_high:
            track = Track(self.next_key, detection.label, detection.box, frame.offset_sec, frame.offset_sec)
            self.active[track.key] = track
            observed.append(track)
            self.next_key += 1
        for key in available:
            track = self.active[key]
            track.misses += 1
            if track.misses > self.max_misses:
                del self.active[key]
        for track in observed:
            retain_largest_crop(track, frame)
        return observed

    def _associate(self, detections, available, offset):
        matches = []
        for index, detection in enumerate(detections):
            for key in available:
                track = self.active[key]
                if track.label != detection.label:
                    continue
                score = overlap(track.box, detection.box)
                if score >= 0.3:
                    matches.append((-score, key, index))
        used = set()
        observed = []
        for _, key, index in sorted(matches):
            if key in available and index not in used:
                track = self.active[key]
                track.box = detections[index].box
                track.last_sec = offset
                track.hits += 1
                track.misses = 0
                available.remove(key)
                used.add(index)
                observed.append(track)
        return observed, [detection for index, detection in enumerate(detections) if index not in used]
