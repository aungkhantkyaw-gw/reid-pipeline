"""Local reference images and compatible current-crop cosine search."""
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
import math
from threading import Lock
from uuid import UUID, uuid4

from PIL import Image, ImageOps
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from .reid import CLASS_FAMILIES, IdentityInput
from .video import CapabilityError

PHOTO_BYTES = 10 * 1024**2
MAX_PIXELS = 16_000_000
MAX_RESULTS_SCANNED = 500
LIFETIME = timedelta(minutes=15)


class SearchError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code = status, code


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference_id: UUID
    candidate_id: int = Field(strict=True, ge=0, lt=100)
    source_keys: list[str] | None = Field(default=None, max_length=100)
    since: AwareDatetime | None = None
    until: AwareDatetime | None = None
    top_k: int = Field(default=20, strict=True, ge=1, le=100)

    @model_validator(mode="after")
    def check_bounds(self):
        if self.since and self.until and self.since > self.until:
            raise ValueError("The start must precede the end.")
        return self


@dataclass
class Reference:
    image: Image.Image
    candidates: list[dict]
    vectors: dict = field(default_factory=dict)


def decode_photo(data):
    if len(data) > PHOTO_BYTES:
        raise SearchError(413, "photo_too_large", "Choose a photo up to 10 MiB.")
    try:
        with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as image:
            if image.width * image.height > MAX_PIXELS:
                raise SearchError(413, "photo_too_large", "Choose a photo up to 16 megapixels.")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Animated photo")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise SearchError(422, "invalid_photo", "Choose a single valid JPEG or PNG image.") from exc


def pixel_box(image, box):
    x1, y1, x2, y2 = box
    return (math.floor(x1 * image.width), math.floor(y1 * image.height),
            math.ceil(x2 * image.width), math.ceil(y2 * image.height))


def candidates_for(image, detections):
    candidates = []
    for detection in detections:
        if detection.label not in CLASS_FAMILIES or not all(map(math.isfinite, detection.box)):
            continue
        box = [min(1, max(0, value)) for value in detection.box]
        if (box[2] - box[0]) * image.width < 1 or (box[3] - box[1]) * image.height < 1:
            continue
        candidates.append({"id": len(candidates), "class": detection.label, "box": box})
        if len(candidates) == 100:
            break
    return candidates


# Use the same current crop and model checks for ranking and opening a match.
CURRENT = """
    FROM track t
    JOIN import_job j ON j.id = t.tracking_run_id AND j.recording_id = t.recording_id
    JOIN recording r ON r.id = j.recording_id
    JOIN track_crop c ON c.track_id = t.id AND c.revision = t.current_crop_revision
    JOIN identity_outcome o ON o.track_id = t.id AND o.crop_revision = c.revision
      AND o.model_identity = (j.active_reid_models ->> t.object_class)
    WHERE j.recording_indexed AND o.state = 'succeeded' AND o.vector IS NOT NULL
      AND o.model_identity = %(model)s AND o.model_family = %(family)s
      AND o.checkpoint_identity = %(checkpoint)s AND o.preprocess_version = %(preprocess)s
      AND t.object_class = ANY(%(classes)s)
"""
OCCURRENCE = "(r.recorded_start + c.media_offset_sec * interval '1 second')"


def model_params(model):
    return dict(model=model.key, family=model.family, checkpoint=model.checkpoint, preprocess=model.preprocess,
                classes=[label for label, family in CLASS_FAMILIES.items() if family == model.family])


def ranked_rows(database, req, result):
    params = dict(model_params(result.model), vector=json.dumps(result.vector, allow_nan=False),
                  sources=req.source_keys, since=req.since, until=req.until, limit=MAX_RESULTS_SCANNED)
    with database.connect() as conn:
        return conn.execute(f"""
            SELECT t.id, c.revision, t.object_class, r.id AS recording_id, r.source_key,
                   c.snapshot_key, r.storage_key, r.content_identity, c.media_offset_sec, {OCCURRENCE} AS recorded_at,
                   o.vector <=> %(vector)s::halfvec AS distance
            {CURRENT}
              AND (%(sources)s::text[] IS NULL OR r.source_key = ANY(%(sources)s))
              AND (%(since)s::timestamptz IS NULL OR {OCCURRENCE} >= %(since)s)
              AND (%(until)s::timestamptz IS NULL OR {OCCURRENCE} <= %(until)s)
            ORDER BY distance, t.id LIMIT %(limit)s
        """, params).fetchall()


class Search:
    def __init__(self, ingestion):
        self.worker = ingestion.worker
        self.database = ingestion.database
        self.media = ingestion.media
        self.references = {}
        self.matches = {}
        self.lock = Lock()

    def _remember(self, cache, value, expires, limit):
        key = uuid4()
        with self.lock:
            if len(cache) >= limit:
                del cache[next(iter(cache))]
            cache[key] = (expires, value)
        return key

    def _read(self, cache, key, kind):
        with self.lock:
            now = datetime.now(timezone.utc)
            for expired in [k for k, (end, _) in cache.items() if end <= now]:
                del cache[expired]
            if key not in cache:
                raise SearchError(410, kind + "_expired", "This " + kind + " expired. Start a new search.")
            return cache[key][1]

    def upload(self, data):
        image = decode_photo(data)
        try:
            detections = self.worker.query(lambda: self.worker.indexer.detector.detect_photo(image))
        except CapabilityError:
            raise
        except (RuntimeError, ValueError, OSError) as exc:
            raise SearchError(503, "detection_failed", "Cannot detect objects in this photo.") from exc
        candidates = candidates_for(image, detections)
        if not candidates:
            return {"reference_id": None, "candidates": [], "preview_url": None, "expires_at": None}
        expires = datetime.now(timezone.utc) + LIFETIME
        key = self._remember(self.references, Reference(image, candidates), expires, 4)
        return {"reference_id": key, "candidates": candidates, "expires_at": expires,
                "preview_url": f"/v1/references/{key}/preview"}

    def preview(self, key):
        image = self._read(self.references, key, "reference").image
        out = BytesIO()
        image.save(out, "JPEG", quality=90)
        return out.getvalue()

    def _embed(self, ref, index):
        candidate = ref.candidates[index]
        label = candidate["class"]
        encoder = self.worker.identity.encoder
        model = encoder.model_for(label)
        cached = ref.vectors.get(index)
        if cached and cached.model == model:
            return cached
        crop = ref.image.crop(pixel_box(ref.image, candidate["box"]))
        results = encoder.vectorize([IdentityInput(index, label, crop)], self.worker.stop)
        if not results or results[0].state != "succeeded" or results[0].model != model:
            raise SearchError(503, "embedding_failed", "The selected object could not be embedded.")
        ref.vectors[index] = results[0]
        return results[0]

    def search(self, req):
        ref = self._read(self.references, req.reference_id, "reference")
        if req.candidate_id >= len(ref.candidates):
            raise SearchError(422, "invalid_candidate", "Select an object in this photo.")
        result = self.worker.query(lambda: self._embed(ref, req.candidate_id))
        hits = []
        for row in ranked_rows(self.database, req, result):
            try:
                if not all(self.media.resolve(row[k]).is_file() for k in ("snapshot_key", "storage_key")):
                    continue
            except (OSError, ValueError):
                continue
            if not math.isfinite(row["distance"]):
                continue
            key = self._remember(self.matches, (row, result.model), datetime.now(timezone.utc) + LIFETIME, 1000)
            hits.append({
                "match_id": key, "source_key": row["source_key"], "class": row["object_class"],
                "recorded_at": row["recorded_at"], "offset_sec": row["media_offset_sec"],
                "cue_sec": min(5.0, row["media_offset_sec"]), "score": 1 - row["distance"],
                "snapshot_url": f"/v1/matches/{key}/snapshot", "excerpt_url": f"/v1/matches/{key}/excerpt",
            })
            if len(hits) == req.top_k:
                break
        return {"effective_mode": "similarity", "matches": hits}

    def match(self, key):
        row, model = self._read(self.matches, key, "match")
        with self.database.connect() as conn:
            current = conn.execute(f"""
                SELECT c.snapshot_key, r.storage_key, r.content_identity, c.media_offset_sec
                {CURRENT} AND t.id = %(id)s AND c.revision = %(revision)s AND r.id = %(recording_id)s
            """, {**row, **model_params(model)}).fetchone()
        if (not current or any(current[k] != row[k] for k in current)
                or self.worker.identity.encoder.model_for(row["object_class"]) != model):
            raise SearchError(410, "stale_match", "The matched object changed. Search again.")
        return current
