"""PostgreSQL reference cache scoped to the standalone database schema."""
from base64 import b64decode, b64encode
from contextlib import contextmanager
import hashlib
import io
import json
import logging
import struct
from threading import Event, Thread
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps
import psycopg
from psycopg.types.json import Jsonb

from .reid import CLASS_FAMILIES, IdentityResult

PHOTO_BYTES = 5 * 1024**2
MAX_PIXELS = 20_000_000
MAX_CANDIDATES = 100
log = logging.getLogger(__name__)


class SearchError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code = status, code


def decode_photo(data):
    if len(data) > PHOTO_BYTES:
        raise SearchError(413, "photo_too_large", "Choose a photo up to 5 MiB.")
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as image:
            if image.width * image.height > MAX_PIXELS:
                raise SearchError(413, "photo_too_large", "Choose a photo up to 20 megapixels.")
            if image.format == "MPO":
                image.seek(0)
            elif getattr(image, "n_frames", 1) != 1:
                raise ValueError("Animated photo")
            return ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError as exc:
        raise SearchError(413, "photo_too_large", "Choose a photo up to 20 megapixels.") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise SearchError(422, "invalid_photo", "Choose a single valid JPEG or PNG image.") from exc


def preview_bytes(image) -> bytes:
    """The display copy: at most 1280 px, JPEG, and none of the source's metadata.

    Comments, EXIF (camera, GPS), XMP and ICC profiles are dropped, so what is
    stored and served back is pixels only.
    """
    image = image.copy()
    image.thumbnail((1280, 1280))
    image.info = {}
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=85)
    return output.getvalue()


def image_hash(image) -> bytes:
    """Key the original RGB pixels, not the resized display copy."""
    digest = hashlib.sha256(struct.pack(">II", *image.size))
    digest.update(image.tobytes())
    return digest.digest()


def cache_key(image, detector):
    config = [2, detector.identity, getattr(detector, "labels", []), list(CLASS_FAMILIES), MAX_CANDIDATES]
    return image_hash(image), hashlib.sha256(json.dumps(config, sort_keys=True).encode()).digest()


def unpack_vector(entry, model, index):
    if not isinstance(entry, dict) or entry.get("identity") != vars(model):
        return None
    encoded = entry.get("vector")
    if not isinstance(encoded, str) or len(encoded) != 10924:
        return None
    try:
        values = np.frombuffer(b64decode(encoded, validate=True), dtype="<f4")
    except ValueError:
        return None
    if values.shape != (2048,) or not np.isfinite(values).all() or not np.isclose(np.linalg.norm(values), 1):
        return None
    return IdentityResult(index, model, "succeeded", values.tolist())


class References:
    def __init__(self, database, settings):
        self.database = database
        self.ttl = settings.reference_ttl
        self.max_bytes = settings.reference_max_bytes
        self.stop = Event()
        self.thread = Thread(target=self._cleanup, daemon=True, name="reid-reference-cleanup")

    def _cleanup(self):
        while not self.stop.wait(60):
            try:
                with self.database.connect() as conn:
                    conn.execute("SET statement_timeout = '5s'")
                    conn.execute("DELETE FROM reid_query_references WHERE expires_at <= now()")
            except psycopg.Error:
                log.warning("ReID reference cleanup unavailable", exc_info=True)

    @contextmanager
    def _locked(self):
        with self.database.connect() as conn, conn.transaction():
            conn.execute("SET LOCAL statement_timeout = '5s'")
            conn.execute("SELECT pg_advisory_xact_lock(hashtext('reid_query_references'))")
            yield conn

    def reuse(self, key, conn=None):
        if conn is None:
            with self.database.connect() as db:
                return self.reuse(key, db)
        return conn.execute(
            """UPDATE reid_query_references
               SET expires_at = clock_timestamp() + make_interval(secs => %s)
               WHERE image_hash = %s AND detector_identity = %s AND expires_at > clock_timestamp()
               RETURNING id, candidates, expires_at""", (self.ttl, *key)
        ).fetchone()

    def save(self, image, candidates, key):
        pixels = io.BytesIO()
        image.info.clear()
        image.save(pixels, format="PNG", compress_level=1)
        preview = preview_bytes(image)
        with self._locked() as conn:
            row = self.reuse(key, conn)
            if row:
                return row
            conn.execute("DELETE FROM reid_query_references WHERE expires_at <= statement_timestamp()")
            row = conn.execute(
                """INSERT INTO reid_query_references
                       (id, pixels, preview, candidates, image_hash, detector_identity, expires_at)
                   VALUES (%s, %s, %s, %s, %s, %s, statement_timestamp() + make_interval(secs => %s))
                   RETURNING id, candidates, expires_at, bytes""",
                (uuid4(), pixels.getvalue(), preview, Jsonb(candidates), *key, self.ttl),
            ).fetchone()
            if row["bytes"] > self.max_bytes:
                raise SearchError(413, "photo_too_large", "The photo exceeds the reference cache budget.")
            conn.execute(
                """DELETE FROM reid_query_references WHERE id IN (
                     SELECT id FROM (
                         SELECT id, sum(bytes) OVER (ORDER BY expires_at DESC, id DESC) AS retained
                         FROM reid_query_references WHERE id <> %s
                     ) recent WHERE retained > %s
                   )""", (row["id"], self.max_bytes - row["bytes"]),
            )
            return row

    def read(self, ref, part="search"):
        columns = {"search": "pixels, candidates, embeddings", "preview": "preview", "candidates": "candidates"}[part]
        with self.database.connect() as conn:
            row = conn.execute(
                f"SELECT {columns} FROM reid_query_references WHERE id = %s AND expires_at > statement_timestamp()",
                (ref,),
            ).fetchone()
        if not row:
            raise SearchError(410, "reference_expired", "Upload the photo again. The reference is unavailable.")
        return row if part == "search" else row[part]

    def cache_embedding(self, ref, index, result):
        entry = Jsonb({"identity": vars(result.model),
                       "vector": b64encode(np.asarray(result.vector, dtype="<f4").tobytes()).decode("ascii")})
        try:
            with self._locked() as conn:
                conn.execute(
                    """WITH updated AS (
                           SELECT id, embeddings || jsonb_build_object(%s::text, %s::jsonb) AS cache,
                                  octet_length(embeddings::text) AS old_cache_bytes
                           FROM reid_query_references
                           WHERE id = %s AND expires_at > statement_timestamp()
                       )
                       UPDATE reid_query_references AS refs SET embeddings = updated.cache
                       FROM updated WHERE refs.id = updated.id
                         AND (SELECT sum(bytes) FROM reid_query_references)
                               - updated.old_cache_bytes + octet_length(updated.cache::text) <= %s""",
                    (str(index), entry, ref, self.max_bytes),
                )
        except psycopg.Error:
            log.warning("Could not cache the ReID query vector", exc_info=True)
