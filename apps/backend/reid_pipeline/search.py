"""Standalone implementation of the Semantic VA ReID search contract."""
from base64 import b64decode, urlsafe_b64encode
from contextlib import contextmanager
from datetime import datetime
from io import BytesIO
import math
import struct
from threading import BoundedSemaphore
from typing import Literal
from uuid import UUID

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .match_media import PlaybackService
from .ranking import CURRENT, model_params, rank, time_bounds
from .references import MAX_CANDIDATES, References, SearchError, cache_key, decode_photo, unpack_vector
from .reid import CLASS_FAMILIES, IdentityInput
from .video import CapabilityError

_MEDIA_ID = struct.Struct("!16sqi")


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference_id: UUID
    candidate_id: int = Field(strict=True, ge=0, lt=MAX_CANDIDATES)
    scene_text: str = Field(default="", max_length=4096)
    ranking_order: Literal["reid_first", "scene_first"] = "reid_first"
    source_keys: list[str] | None = Field(default=None, max_length=100)
    streams: list[str] | None = None
    stream_groups: list[str] = Field(default_factory=list)
    since: datetime | None = None
    until: datetime | None = None
    clock: Literal["ingest", "capture", "recorded"] = "recorded"
    top_k: int = Field(default=20, strict=True, ge=1, le=100)

    @model_validator(mode="after")
    def check_bounds(self):
        if self.streams is not None and self.source_keys is not None:
            raise ValueError("Specify streams or source_keys.")
        try:
            time_bounds(self)
        except (SearchError, OverflowError, OSError) as exc:
            raise ValueError("Invalid time range.") from exc
        return self


def eligible_boxes(detections, width: int, height: int) -> list[dict]:
    """Keep valid normalized boxes with at least one pixel on each axis."""
    boxes = []
    for label, score, raw_box in detections:
        if label not in CLASS_FAMILIES or not math.isfinite(score) or not all(map(math.isfinite, raw_box)):
            continue
        x1, y1, x2, y2 = box = [max(0.0, min(1.0, value)) for value in raw_box]
        if x1 >= x2 or y1 >= y2:
            continue
        if (x2 - x1) * width < 1 or (y2 - y1) * height < 1:
            continue
        boxes.append({"class": label, "box": box, "score": score})
    boxes.sort(key=lambda box: -box["score"])
    return [
        {"id": index, "class": box["class"], "box": box["box"]}
        for index, box in enumerate(boxes[:MAX_CANDIDATES])
    ]


def pixel_box(image, box):
    x1, y1, x2, y2 = box
    return (math.floor(x1 * image.width), math.floor(y1 * image.height),
            math.ceil(x2 * image.width), math.ceil(y2 * image.height))


def candidates_for(image, detections):
    return eligible_boxes(((d.label, d.score, d.box) for d in detections), image.width, image.height)


def media_id(run_id: UUID, track_key: int, revision: int) -> str:
    return urlsafe_b64encode(_MEDIA_ID.pack(run_id.bytes, track_key, revision)).decode()


def parse_media_id(value: str) -> tuple[UUID, int, int]:
    try:
        if len(value) != 40:
            raise ValueError
        raw_id, track_key, revision = _MEDIA_ID.unpack(b64decode(value, altchars=b"-_", validate=True))
        return UUID(bytes=raw_id), track_key, revision
    except (ValueError, struct.error) as exc:
        raise SearchError(410, "stale_match", "This object result is unavailable. Search again.") from exc


class Search:
    def __init__(self, ingestion):
        self.worker = ingestion.worker
        self.database = ingestion.database
        self.media = ingestion.media
        self.playback = PlaybackService(self.media.resolve("thumbnails/playback"))
        self.references = References(self.database, ingestion.settings)
        self.slots = BoundedSemaphore(1)

    @contextmanager
    def prepare(self):
        if not self.slots.acquire(blocking=False):
            raise SearchError(429, "busy", "Reference preparation is busy. Try again shortly.")
        try:
            self.worker.require_ready()
            yield
        except CapabilityError:
            raise
        except (RuntimeError, ValueError, OSError) as exc:
            raise SearchError(503, "reference_failed", "Cannot process the selected reference.") from exc
        finally:
            self.slots.release()

    def upload(self, data):
        with self.prepare():
            image = decode_photo(data)
            detector = self.worker.indexer.detector
            key = cache_key(image, detector)
            row = self.references.reuse(key)
            if row is None:
                detections = self.worker.query(lambda: detector.detect_photo(image))
                candidates = candidates_for(image, detections)
                if not candidates:
                    result = {"reference_id": None, "candidates": [], "preview_url": None, "expires_at": None}
                    if image.height < getattr(detector, "height", 640):
                        result["retry_height"] = getattr(detector, "height", 640)
                    return result
                row = self.references.save(image, candidates, key)
            ref = row["id"]
            return {"reference_id": ref, "candidates": row["candidates"], "expires_at": row["expires_at"],
                    "preview_url": f"/v1/references/{ref}/preview"}

    def preview(self, key):
        return self.references.read(key, "preview")

    def _embed(self, ref, index):
        row = self.references.read(ref)
        if index >= len(row["candidates"]):
            raise SearchError(422, "invalid_candidate", "Select an object in this photo.")
        candidate = row["candidates"][index]
        label = candidate["class"]
        encoder = self.worker.identity.encoder
        model = encoder.model_for(label)
        cached = unpack_vector(row["embeddings"].get(str(index)), model, index)
        if cached:
            return cached
        with Image.open(BytesIO(row["pixels"])) as image:
            crop = image.crop(pixel_box(image, candidate["box"]))
        inputs = [IdentityInput(index, label, crop)]
        results = self.worker.query(lambda: encoder.vectorize(inputs, self.worker.stop))
        if not results or results[0].state != "succeeded" or results[0].model != model:
            raise SearchError(503, "embedding_failed", "The selected object could not be embedded.")
        self.references.cache_embedding(ref, index, results[0])
        return results[0]

    def search(self, req):
        scene = None
        with self.prepare():
            result = self._embed(req.reference_id, req.candidate_id)
            text = req.scene_text.strip()
            if text:
                encoder = self.worker.indexer.scene
                if not encoder:
                    raise SearchError(422, "scene_unavailable", "Scene ranking needs a local Cosmos model.")
                scene = encoder.key, self.worker.query(lambda: encoder.text(text))
        hits = []
        for row in rank(self.database, self.media, req, result, scene):
            key = media_id(row["job_id"], row["track_key"], row["revision"])
            hits.append({
                "match_id": key, "source_key": row["source_key"], "class": row["object_class"],
                "recorded_at": row["recorded_at"], "offset_sec": row["media_offset_sec"],
                "cue_sec": min(5.0, row["media_offset_sec"]), "score": 1 - row["distance"],
                "snapshot_url": f"/v1/matches/{key}/snapshot", "excerpt_url": f"/v1/matches/{key}/excerpt",
            })
        return {"effective_mode": req.ranking_order if scene else "similarity", "matches": hits}

    def match(self, key):
        job, track, revision = parse_media_id(key)
        with self.database.connect() as conn:
            row = conn.execute("SELECT class AS object_class FROM track_appearance WHERE run_id=%s AND track_key=%s",
                               (job, track)).fetchone()
            if row and row["object_class"] in CLASS_FAMILIES:
                self.worker.require_ready()
                model = self.worker.identity.encoder.model_for(row["object_class"])
                current = conn.execute(f"""
                    SELECT ta.crop_path AS snapshot_key, ta.snapshot_sha256, sr.url AS storage_key,
                           sr.content_identity, ta.media_ts AS media_offset_sec
                    {CURRENT} AND tr.run_id = %(job)s AND tr.track_key = %(track)s AND tr.crop_revision = %(revision)s
                """, dict(model_params(model), job=job, track=track, revision=revision)).fetchone()
                if current:
                    return current
        raise SearchError(410, "stale_match", "The matched object changed. Search again.")
