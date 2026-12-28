"""Install the recorded-file schema or upgrade an earlier standalone library atomically."""
from importlib.resources import files

from psycopg import sql


LEGACY = ("recording", "import_job", "recording_checkpoint", "clip_window", "track", "track_crop", "identity_outcome")


def install_schema(conn, schema):
    root = files("reid_pipeline")
    tables = {row["tablename"] for row in conn.execute(
        "SELECT tablename FROM pg_tables WHERE schemaname=%s", (schema,),
    ).fetchall()}
    if "track_appearance" in tables and "crop_publication" not in tables:
        raise RuntimeError("Use a dedicated standalone schema, not a Semantic VA library.")
    upgrading = "import_job" in tables
    if upgrading:
        if not set(LEGACY).issubset(tables) or "stream_runs" in tables:
            raise RuntimeError("Unexpected or partial legacy schema. The upgrade has been cancelled.")
        if not conn.execute("SELECT pg_try_advisory_xact_lock(2711907, hashtext(%s)) AS ok",
                            (schema,)).fetchone()["ok"]:
            raise RuntimeError("Stop the previous recording worker before upgrading the library.")
        names = [name for name in (*LEGACY, "crop_publication", "stream_groups") if name in tables]
        for name in names:
            conn.execute(sql.SQL("ALTER TABLE {} RENAME TO {}").format(
                sql.Identifier(schema, name), sql.Identifier("legacy_" + name)))
    conn.execute(root.joinpath("schema.sql").read_text(encoding="utf-8"))
    if not upgrading:
        return
    conn.execute(root.joinpath("upgrade.sql").read_text(encoding="utf-8"))
    if "crop_publication" in tables:
        conn.execute("""INSERT INTO crop_publication
                        SELECT t.tracking_run_id, t.track_key, p.revision, p.jpeg
                        FROM legacy_crop_publication p JOIN legacy_track t ON t.id=p.track_id
                        WHERE t.current_crop_revision=p.revision""")
    if "stream_groups" in tables:
        conn.execute("""INSERT INTO stream_groups (id,name) SELECT gen_random_uuid(), name FROM legacy_stream_groups;
                        INSERT INTO stream_group_streams
                        SELECT g.id, unnest(l.members) FROM legacy_stream_groups l JOIN stream_groups g USING(name)
                        ON CONFLICT DO NOTHING""")
    # The rename locks exclude old writers until commit. Keep all populated originals,
    # including superseded crop versions, for audit. Retire only an entirely empty schema.
    archives = [sql.Identifier(schema, "legacy_" + name) for name in names]
    if not any(conn.execute(sql.SQL("SELECT 1 FROM {} LIMIT 1").format(name)).fetchone() for name in archives):
        conn.execute(sql.SQL("DROP TABLE {} RESTRICT").format(sql.SQL(", ").join(archives)))
