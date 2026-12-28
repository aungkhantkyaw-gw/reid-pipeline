import io
import json
import os
from pathlib import Path
from threading import Event
from uuid import uuid4, uuid5

import numpy as np
from PIL import Image
import psycopg
import pytest

from reid_pipeline.database import Window
from reid_pipeline.identity_work import IdentityIndexer
from reid_pipeline.ingest import RecordingWorker
from reid_pipeline.media import MediaStore
from reid_pipeline.reid import (
    CLASS_FAMILIES, CONTRACTS, UNSUPPORTED, IdentityInput, IdentityResult, ModelIdentity, ReidEncoder,
)
from reid_pipeline.tracking import Crop, Track
from reid_pipeline.video import CapabilityError, load_cuda


PERSON = ModelIdentity("person", "manifest-person", "checkpoint-person", "preprocess-person")
VEHICLE = ModelIdentity("vehicle", "manifest-vehicle", "checkpoint-vehicle", "preprocess-vehicle")
MODELS = {"person": PERSON, "car": VEHICLE, "truck": VEHICLE, "bus": VEHICLE}
VECTOR = [1.0] + [0.0] * 2047


class StoredCropEncoder:
    def __init__(self):
        self.seen = {}

    def model_for(self, label):
        return MODELS.get(label, UNSUPPORTED)

    def active_identities(self):
        return {**{label: model.key for label, model in MODELS.items()}, "*": UNSUPPORTED.key}

    def vectorize(self, inputs, stop):
        results = []
        for item in inputs:
            self.seen[item.label] = np.asarray(item.rgb).copy()
            results.append(IdentityResult(item.key, self.model_for(item.label), "succeeded", VECTOR))
        return results


def selected_crop(job, media, track_key, label, offset, size=(24, 16), color=(30, 100, 190)):
    image = Image.new("RGB", size, color)
    stream = io.BytesIO()
    image.save(stream, "JPEG")
    # Legacy immutable files remain readable alongside new run-scoped snapshots.
    from hashlib import sha256
    key = f"crops/{uuid5(job['id'], str(track_key))}/{sha256(stream.getvalue()).hexdigest()}.jpg"
    path = media.resolve(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(stream.getvalue())
    crop = Crop(size[0] * size[1], offset, size[1], key=key)
    return Track(track_key, label, (0.0, 0.0, 1.0, 1.0), 0.0, offset, best=crop)


def indexed_job(database, connection, media, tracks):
    recording_id, job_id = uuid4(), uuid4()
    database.register({
        "id": recording_id, "source_key": "test", "storage_key": f"recordings/{recording_id}.video",
        "content_identity": "recording", "recorded_start": None, "duration_sec": 30,
    }, job_id, {})
    job = database.claim(connection)
    evidence = [selected_crop(job, media, *track) for track in tracks]
    database.save_window(connection, job, Window(1, 0, 24, {}), evidence, {"sequence": 1, "offset": 24})
    database.finish_index(connection, job)
    return job, evidence


def stored_vector(result):
    return json.loads(result["vector"])


@pytest.mark.integration
def test_reenter_embedding_only_retries_failed_current_crops(database, tmp_path):
    media = MediaStore(tmp_path)
    worker = IdentityIndexer(database, media, StoredCropEncoder())
    with database.connect() as connection:
        job, initial = indexed_job(database, connection, media, [(1, "person", 1), (2, "person", 2), (3, "person", 3)])
        assert worker.prepare(connection, job)
        for key in (1, 2):
            failed = IdentityResult((key, 1, initial[key-1].best.key), PERSON, "failed", failure="crop_unavailable")
            assert database.evidence.save_outcome(connection, job, failed)
        assert worker.embed_batch(connection, job, Event())
        with connection.transaction():
            database.evidence.publish(connection, job, [selected_crop(job, media, 2, "person", 4, (24, 20))])
        assert worker.prepare(connection, job)
        assert worker.embed_batch(connection, job, Event())
        rows = connection.execute(
            """SELECT track_key, crop_revision, status AS state FROM track_reid
               ORDER BY track_key, crop_revision"""
        ).fetchall()
        assert [(r["track_key"], r["crop_revision"], r["state"]) for r in rows] == [
            (1, 1, "succeeded"), (2, 2, "succeeded"), (3, 1, "succeeded"),
        ]


@pytest.mark.integration
def test_TC12_reject_an_embedding_for_a_superseded_crop(database, tmp_path):
    media = MediaStore(tmp_path)
    worker = IdentityIndexer(database, media, StoredCropEncoder())
    with database.connect() as connection:
        job, _ = indexed_job(database, connection, media, [(1, "person", 12)])
        assert worker.prepare(connection, job)
        original = database.evidence.pending(connection, job["id"], 4)[0]
        newer = selected_crop(job, media, 1, "person", 18, (48, 32))
        with database.connect() as publisher, publisher.transaction():
            database.evidence.publish(publisher, job, [newer])
        result = IdentityResult((original["track_key"], original["revision"], original["snapshot_key"]), PERSON, "succeeded", VECTOR)
        assert database.evidence.save_outcome(connection, job, result) is False
        assert connection.execute("SELECT count(*) AS n FROM track_reid WHERE embedding IS NOT NULL").fetchone()["n"] == 0
        pending = database.evidence.pending(connection, job["id"], 4)
        assert [(row["revision"], row["snapshot_key"]) for row in pending] == [(2, newer.best.key)]
        assert database.progress(job["id"])[0]["counts"] == {"pending": 1, "searchable": 0, "failed": 0, "skipped": 0}


@pytest.mark.integration
def test_TC13_keep_an_import_incomplete_with_a_pending_crop(database, tmp_path):
    media = MediaStore(tmp_path)
    worker = IdentityIndexer(database, media, StoredCropEncoder())
    with database.connect() as connection:
        job, _ = indexed_job(database, connection, media, [(key, "person", key) for key in range(1, 5)])
        assert worker.prepare(connection, job)
        for crop in database.evidence.pending(connection, job["id"], 3):
            result = IdentityResult((crop["track_key"], crop["revision"], crop["snapshot_key"]), PERSON, "succeeded", VECTOR)
            assert database.evidence.save_outcome(connection, job, result)
        database.finalize(connection, job)
    receipt = database.progress(job["id"])[0]
    assert receipt["state"] == "incomplete"
    assert receipt["failure"]["code"] == "identity_pending"
    assert receipt["counts"] == {"pending": 1, "searchable": 3, "failed": 0, "skipped": 0}


@pytest.mark.integration
def test_TC14_verify_the_direct_resize_person_and_vehicle_model_contracts(database, tmp_path):
    try:
        torch = load_cuda(0)
    except CapabilityError as exc:
        pytest.skip(str(exc))
    manifest = os.environ.get("REID_TEST_MODEL_MANIFEST") or os.environ.get("REID_MODEL_MANIFEST")
    if not manifest:
        pytest.skip("Set REID_TEST_MODEL_MANIFEST to the pinned direct-resize fixture manifest and model directory.")
    encoder = ReidEncoder(Path(manifest), 0)
    encoder.initialize(torch)
    pins = json.loads((Path(__file__).parent / "fixtures/dlp02/reid-manifest.json").read_text(encoding="utf-8"))
    runtime_manifest = json.loads(Path(manifest).read_text(encoding="utf-8"))
    for family in CONTRACTS:
        for key in ("artifact_sha256", "checkpoint_sha256", "preprocess_version", "size_hw"):
            assert runtime_manifest[family][key] == pins[family][key]

    pixels_by_family = {"person": [], "vehicle": []}

    def observe(family, module):
        def forward(pixels):
            assert pixels.is_cuda
            pixels_by_family[family].append(pixels.detach().cpu().numpy())
            return module(pixels)
        return forward

    for family, (model, module) in encoder.models.items():
        encoder.models[family] = model, observe(family, module)

    media = MediaStore(tmp_path)
    worker = IdentityIndexer(database, media, encoder)
    reference_inputs = []
    with database.connect() as connection:
        job, crops = indexed_job(database, connection, media, [
            (1, "person", 12, (13, 61), (15, 174, 42)),
            (2, "car", 18, (69, 15), (199, 36, 92)),
        ])
        assert worker.prepare(connection, job)
        for track in crops:
            with Image.open(media.resolve(track.best.key)) as image:
                reference_inputs.append(IdentityInput(f"candidate-{track.key}", track.label, image.convert("RGB")))
        assert worker.embed_batch(connection, job, Event())
        rows = connection.execute(
            """SELECT class AS object_class, reid_kind AS model_family, model_id AS model_identity,
                      checkpoint_sha256 AS checkpoint_identity, preprocess_version, embedding::text AS vector
               FROM track_reid JOIN track_appearance USING (run_id, track_key)"""
        ).fetchall()

    query_vectors = encoder.vectorize(reference_inputs, Event())
    assert len(rows) == len(query_vectors) == 2
    for query, item, expected_size in zip(query_vectors, reference_inputs, [(384, 128), (256, 256)], strict=True):
        family = CLASS_FAMILIES[item.label]
        packed = pixels_by_family[family]
        assert len(packed) == 2
        assert packed[0].shape == (1, 3, *expected_size)
        expected = np.asarray(item.rgb.resize(expected_size[::-1], Image.Resampling.BICUBIC)).transpose(2, 0, 1)
        np.testing.assert_array_equal(packed[0][0], expected)
        np.testing.assert_array_equal(packed[0], packed[1])
        assert query.model.stored_id == f"{family}-sbs-r50-ibn-{pins[family]['artifact_sha256'][:16]}"
        row = next(row for row in rows if row["object_class"] == item.label)
        assert query.key == item.key
        assert query.state == "succeeded"
        assert (row["model_family"], row["model_identity"], row["checkpoint_identity"], row["preprocess_version"]) == (
            family, query.model.stored_id, pins[family]["checkpoint_sha256"], pins[family]["preprocess_version"],
        )
        assert len(query.vector) == 2048 and np.linalg.norm(query.vector) == pytest.approx(1, abs=1e-5)
        assert np.linalg.norm(stored_vector(row)) == pytest.approx(1, abs=1e-3)
        np.testing.assert_allclose(stored_vector(row), query.vector, atol=3e-4, rtol=5e-4)


@pytest.mark.integration
def test_TC15_keep_a_prior_crop_and_outcome_if_a_new_publication_fails(database, tmp_path):
    media = MediaStore(tmp_path)
    worker = IdentityIndexer(database, media, StoredCropEncoder())
    with database.connect() as connection:
        job, evidence = indexed_job(database, connection, media, [(1, "person", 12)])
        assert worker.prepare(connection, job)
        assert worker.embed_batch(connection, job, Event())
        new = selected_crop(job, media, 1, "person", 18, (48, 32), (189, 52, 4))
        assert new.best.key != evidence[0].best.key and media.resolve(new.best.key).exists()
        with pytest.raises(psycopg.errors.CheckViolation), connection.transaction():
            connection.execute("UPDATE recording_imports SET state = 'indexing' WHERE id = %s", (job["id"],))
            database.save_window(connection, job, Window(2, 24, 24, {}), [new], {"sequence": 2, "offset": 27})
        row = connection.execute(
            """SELECT c.crop_revision AS revision, c.crop_path AS snapshot_key, c.media_ts AS media_offset_sec,
                      r.embedding::text AS vector FROM track_appearance c
               JOIN track_reid r USING (run_id,track_key,crop_revision,crop_path)"""
        ).fetchone()
        assert row["revision"] == 1 and row["media_offset_sec"] == 12
        assert row["snapshot_key"] == evidence[0].best.key and media.resolve(row["snapshot_key"]).is_file()
        assert stored_vector(row) == VECTOR
        assert database.progress(job["id"])[0]["last_committed_offset"] == 24


@pytest.mark.integration
def test_TC16_finish_current_outcome_rows_and_skip_unsupported_crops(database, tmp_path):
    media = MediaStore(tmp_path)
    encoder = StoredCropEncoder()
    worker = IdentityIndexer(database, media, encoder)
    with database.connect() as connection:
        job, crops = indexed_job(database, connection, media, [
            (1, "person", 12, (14, 25), (14, 82, 134)),
            (2, "truck", 18, (38, 12), (123, 49, 34)),
            (3, "bicycle", 19),
        ])
        runtime = RecordingWorker(database, None, lambda: None, worker)
        runtime.process_identity_claim(connection, database.next_identity_job(connection))
        for track in crops[:2]:
            with Image.open(media.resolve(track.best.key)) as exact:
                np.testing.assert_array_equal(encoder.seen[track.label], np.asarray(exact.convert("RGB")))
        assert "bicycle" not in encoder.seen
        rows = connection.execute(
            """SELECT class AS object_class, reid_kind AS model_family, status AS state,
                      embedding::text AS vector, error_code AS failure_code
               FROM track_reid JOIN track_appearance USING(run_id,track_key) ORDER BY track_key"""
        ).fetchall()
        assert [(row["object_class"], row["model_family"], row["state"]) for row in rows] == [
            ("person", "person", "succeeded"),
            ("truck", "vehicle", "succeeded"),
            ("bicycle", None, "skipped"),
        ]
        assert stored_vector(rows[0]) == stored_vector(rows[1]) == VECTOR
        assert rows[2]["vector"] is None and rows[2]["failure_code"] == "unsupported_class"

    receipt = database.progress(job["id"])[0]
    assert receipt["state"] == "complete"
    assert receipt["failure"] is None
    assert receipt["counts"] == {"pending": 0, "searchable": 2, "failed": 0, "skipped": 1}


@pytest.mark.integration
def test_one_jpeg_per_run_and_track_survives_rollback_and_publication_failure(database, tmp_path, monkeypatch):
    from reid_pipeline.media import crop_key

    media = MediaStore(tmp_path)
    with database.connect() as conn:
        job, _ = indexed_job(database, conn, media, [])
        key = crop_key(job["id"], 1)
        path = media.resolve(key)

        def publish(height):
            stream = io.BytesIO()
            Image.new("RGB", (12, height), "navy").save(stream, "JPEG", quality=92)
            crop = Crop(12 * height, 1, height, key=key, jpeg=stream.getvalue())
            track = Track(1, "person", (0., 0., 1., 1.), 0., 1., best=crop)
            database.evidence.publish(conn, job, [track])

        with conn.transaction():
            publish(20)
        database.evidence.flush_crops(conn, media)
        original = path.read_bytes()
        with pytest.raises(RuntimeError), conn.transaction():
            publish(30)
            raise RuntimeError("Simulate rollback")
        database.evidence.flush_crops(conn, media)
        assert path.read_bytes() == original
        with conn.transaction():
            publish(25)
            publish(24)
        with monkeypatch.context() as patch:
            def fail(*args):
                raise OSError("Disk full")
            patch.setattr(media, "publish_crop", fail)
            with pytest.raises(OSError):
                database.evidence.flush_crops(conn, media)
        assert path.read_bytes() == original
    with database.connect() as conn:
        database.evidence.flush_crops(conn, media)
        assert list(path.parent.iterdir()) == [path]
        with Image.open(path) as crop:
            assert crop.size == (12, 25)
        assert conn.execute("SELECT crop_revision AS current_crop_revision FROM track_appearance").fetchone()["current_crop_revision"] == 2
        assert conn.execute("SELECT * FROM crop_publication").fetchall() == []
