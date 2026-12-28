"""Semantic VA detector tracking and crop selection with standalone persistence."""
from dataclasses import dataclass, field
from collections import defaultdict
from io import BytesIO
import pathlib
from types import SimpleNamespace

from PIL import Image

from . import bytetrack
from .video import Frame


@dataclass
class Crop:
    area_pixels: int
    offset_sec: float
    height_px: int
    key: str | None = None
    jpeg: bytes | None = field(default=None, repr=False)


@dataclass
class Track:
    """Durable evidence from a confirmed ByteTrack track."""
    key: int
    label: str
    box: tuple[float, float, float, float]
    first_sec: float
    last_sec: float
    best: Crop | None = None
    details: dict = field(default_factory=dict)


def _keep_best_crops(tracks, detections, item) -> None:
    """Keep each track's largest sighting, cropped from the full-resolution frame.

    Runs on the detector thread and stays on the GPU until a crop actually
    replaces the incumbent, so an object that never gets bigger costs one
    comparison per frame and no copy.
    """
    by_id = {t.track_id: t for t in tracks}
    h, w = item.full.shape[-2:]
    for det in detections:
        track = by_id.get(det.track_id)
        if track is None:
            continue
        x0, y0, x1, y1 = det.bbox
        # round, not int: a normalised box of 0.50 - 0.40 is 0.0999... in
        # float, so truncation calls a 108px person 107 and biases every crop
        # height down by up to a pixel. `crop_px` is compared against thresholds
        # and bucketed in evaluations, so the bias would be systematic.
        px = round((y1 - y0) * h)
        if px <= track.best_px:
            continue
        a, b = max(int(x0 * w), 0), max(int(y0 * h), 0)
        c, d = min(int(x1 * w), w), min(int(y1 * h), h)
        if c - a < 4 or d - b < 4:
            continue
        track.best_crop = item.full[:, b:d, a:c].to("cpu").numpy()
        track.best_px = px
        track.best_pts = item.pts


def evidence(track: bytetrack.Track) -> Track:
    # Publish only newly selected crops. A restored track keeps its best_px
    # and best_pts while the already published JPEG stays in the media store.
    crop = None
    if track.best_crop is not None:
        pixels = track.best_crop.transpose(1, 2, 0)
        with BytesIO() as buffer:
            Image.fromarray(pixels).save(buffer, format="JPEG", quality=92)
            crop = Crop(pixels.shape[0] * pixels.shape[1], track.best_pts, track.best_px, jpeg=buffer.getvalue())
    return Track(track.track_id, track.cls, track.bbox, track.first_pts, track.last_pts, best=crop,
                 details={"hits": track.hits, "path": track.path, "zones": sorted(track.zones),
                          "first_wall": track.first_wall, "last_wall": track.last_wall})


class Tracker(bytetrack.ByteTrack):
    """Checkpoint the source tracker in insertion order, including tentative tracks."""

    def __init__(self, next_key=1):
        self.next_key = next_key
        super().__init__(ids=self._allocate())

    def _allocate(self):
        while True:
            key = self.next_key
            self.next_key += 1
            yield key

    def update_frame(self, observations, frame: Frame, zones=()):
        detections = [bytetrack.Detection(d.label, d.score, d.box) for d in observations]
        tracked = self.update(detections, frame.offset_sec)
        _keep_best_crops(self.tracks(), tracked, SimpleNamespace(full=frame.rgb, pts=frame.offset_sec))
        _zone_hits(zones, tracked)
        return tracked

    def snapshot(self):
        tracks = []
        for track in self._tracks:
            row = vars(track).copy()
            del row["best_crop"]
            row["zones"] = sorted(track.zones)
            tracks.append(row)
        return {"next_key": self.next_key, "tracks": tracks}

    @classmethod
    def restore(cls, state):
        tracker = cls(state["next_key"])
        for row in state["tracks"]:
            tracker._tracks.append(bytetrack.Track(**{**row, "zones": set(row["zones"])}))
        return tracker


def _zone_hits(zones, dets) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for zone in zones:
        counts: dict[str, int] = defaultdict(int)
        for d in dets:
            if zone.contains(d.centroid):
                counts[d.cls] += 1
                d.zones.add(zone.name)
        if counts:
            out[zone.name] = dict(counts)
    return out


@dataclass
class Zone:
    """A named polygon in NORMALISED coordinates.

    Normalised so a resolution change does not silently move every zone.
    """

    name: str
    polygon: list[tuple[float, float]]

    def contains(self, point) -> bool:
        x, y = point
        inside = False
        n = len(self.polygon)
        for i in range(n):
            x0, y0 = self.polygon[i]
            x1, y1 = self.polygon[(i + 1) % n]
            if (y0 > y) != (y1 > y):
                t = (y - y0) / (y1 - y0) if y1 != y0 else 0.0
                if x < x0 + t * (x1 - x0):
                    inside = not inside
        return inside


def load_zones(path: str | None) -> dict[str, list[Zone]]:
    if not path:
        return {}
    file = pathlib.Path(path)
    if not file.exists():
        return {}
    import yaml

    raw = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    out: dict[str, list[Zone]] = {}
    for stream_id, zones in raw.items():
        parsed = []
        for zone in zones or []:
            if "polygon" not in zone:
                continue
            parsed.append(Zone(name=zone["name"],
                               polygon=[tuple(p) for p in zone["polygon"]]))
        out[stream_id] = parsed
    return out
