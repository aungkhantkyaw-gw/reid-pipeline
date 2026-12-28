"""Exercise both deployed standalone schema generations without a real library."""
from pathlib import Path
from uuid import uuid4

from psycopg import sql
from psycopg.types.json import Jsonb
import pytest

from reid_pipeline.database import Database
from reid_pipeline.ranking import ranked_rows
from reid_pipeline.reid import IdentityResult
from reid_pipeline.search import SearchRequest
from test_identity_outcomes import PERSON, VECTOR


@pytest.mark.integration
@pytest.mark.parametrize("old_seven", [True, False])
def test_preserve_import_current_crop_and_query_on_upgrade(database, old_seven):
    # Build a legacy library in a separate randomly named test schema.
    legacy = Database(database.dsn, "reid_test_" + uuid4().hex)
    namespace = sql.Identifier(legacy.schema)
    with database.connect() as c:
        c.execute(sql.SQL("CREATE SCHEMA {}").format(namespace))
    try:
        _verify_upgrade(legacy, old_seven)
    finally:
        with database.connect() as c:
            c.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(namespace))


def _verify_upgrade(db, old_seven):
    old = (Path(__file__).parent / "fixtures/standalone_v1.sql").read_text(encoding="utf-8")
    if old_seven:
        old = old.split("-- Existing content-addressed")[0]
    recording, run, track, reference = uuid4(), uuid4(), uuid4(), uuid4()
    with db.connect() as c, c.transaction():
        c.execute(old)
        c.execute("""INSERT INTO recording (id,source_key,storage_key,content_identity,recorded_start,duration_sec)
                     VALUES (%s,'cam','recordings/a.video','digest',now(),8)""", (recording,))
        c.execute("""INSERT INTO import_job (id,recording_id,state,pipeline_identity,recording_indexed,active_reid_models)
                     VALUES (%s,%s,'complete','{}',true,%s)""", (run,recording,Jsonb({"person": PERSON.key})))
        c.execute("INSERT INTO recording_checkpoint VALUES (%s,1,5,%s)", (run,Jsonb({"sequence": 1})))
        c.execute("INSERT INTO clip_window VALUES (%s,%s,1,0,5,%s)", (recording,run,Jsonb({"track_ids":[1]})))
        c.execute("INSERT INTO track VALUES (%s,%s,%s,1,'person',0,5,NULL)", (track,recording,run))
        c.execute("""INSERT INTO track_crop (track_id,revision,snapshot_key,area_pixels,media_offset_sec,height_px)
                     VALUES (%s,1,'crops/old.jpg',100,1,10),(%s,2,'crops/best.jpg',200,2,20)""", (track,track))
        c.execute("UPDATE track SET current_crop_revision=2")
        c.execute("""INSERT INTO identity_outcome
                     SELECT %s, rev,%s,'person',%s,%s,'succeeded',%s::halfvec,NULL
                     FROM generate_series(1,2) rev""", (track,PERSON.key,PERSON.checkpoint,PERSON.preprocess,str(VECTOR)))
        if not old_seven:
            c.execute("INSERT INTO stream_groups VALUES ('yard', ARRAY['cam'])")
            c.execute("INSERT INTO crop_publication VALUES (%s,2,%s)", (track,b"staged"))
            c.execute("""INSERT INTO reid_query_references
                         (id,pixels,preview,candidates,image_hash,detector_identity,expires_at)
                         VALUES (%s,'a','b','[]','c','d',now()+interval '1 hour')""", (reference,))
            c.execute("UPDATE clip_window SET scene_model='scene',scene_vector=%s::halfvec", (str(VECTOR[:768]),))
    with db.own_runtime(), pytest.raises(RuntimeError, match="previous recording worker"):
        db.initialize()
    db.initialize()
    db.initialize()
    job, = db.progress(run)
    assert job["recording_id"] == recording and job["counts"]["searchable"] == 1
    assert job["last_committed_offset"] == 5 and job["state"] == "complete"
    with db.connect() as c:
        assert c.execute("SELECT count(*) AS n FROM legacy_track_crop").fetchone()["n"] == 2
        assert c.execute("SELECT count(*) AS n FROM track_appearance").fetchone()["n"] == 1
        assert c.execute("SELECT count(*) AS n FROM track_reid").fetchone()["n"] == 1
        assert c.execute("SELECT track_ids FROM clip_cv").fetchone()["track_ids"] == [1]
        assert c.execute("SELECT resume_state FROM recording_imports").fetchone()["resume_state"] == {"sequence":1}
        assert not c.execute("""SELECT 1 FROM information_schema.columns WHERE table_schema=current_schema()
                               AND table_name='track_appearance' AND column_name IN ('embedding','model_id')""").fetchall()
        if not old_seven:
            assert c.execute("SELECT id FROM reid_query_references").fetchone()["id"] == reference
            assert c.execute("SELECT jpeg FROM crop_publication").fetchone()["jpeg"] == b"staged"
            assert c.execute("SELECT vector_dims(embedding) AS n FROM clip_vectors").fetchone()["n"] == 768
        req = SearchRequest(reference_id=reference,candidate_id=0,stream_groups=[] if old_seven else ["yard"])
        hit, = ranked_rows(c, req, IdentityResult(0,PERSON,"succeeded",VECTOR), 5)
        assert (hit["job_id"],hit["revision"],hit["snapshot_key"],hit["distance"]) == (run,2,"crops/best.jpg",0)
