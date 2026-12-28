"""Compatible track retrieval and the two Semantic VA scene ranking orders."""
from datetime import timezone
import json
import math

from .references import SearchError
from .reid import CLASS_FAMILIES

MAX_RESULTS_SCANNED = 500

# Use the same current crop and model checks for ranking and opening a match.
CURRENT = """
    FROM track_reid tr
    JOIN track_appearance ta USING (run_id, track_key)
    JOIN stream_runs sr ON sr.run_id = ta.run_id AND sr.stream_id = ta.stream_id
    WHERE tr.status = 'succeeded' AND tr.embedding IS NOT NULL
      AND tr.crop_revision = ta.crop_revision AND tr.crop_path = ta.crop_path AND tr.crop_px = ta.crop_px
      AND sr.is_file AND ta.media_ts >= 0 AND ta.media_ts < 'Infinity'::double precision
      AND tr.model_id IN (%(model)s, %(legacy_id)s) AND tr.reid_kind = %(family)s
      AND tr.checkpoint_sha256 = %(checkpoint)s AND tr.preprocess_version = %(preprocess)s
      AND ta.class = ANY(%(classes)s)
      AND EXISTS (SELECT 1 FROM recording_imports j WHERE j.id=tr.run_id AND j.completed
                  AND %(legacy_id)s = (j.active_reid_models ->> ta.class))
"""
GROUPS = """
    SELECT name, ARRAY(SELECT stream_id FROM stream_group_streams
                       WHERE group_id=g.id ORDER BY stream_id) AS members FROM stream_groups g
"""


def model_params(model):
    return dict(model=model.stored_id, legacy_id=model.key, family=model.family, checkpoint=model.checkpoint, preprocess=model.preprocess,
                classes=[label for label, family in CLASS_FAMILIES.items() if family == model.family])


def _reorder_rrf(rows: list, scores: dict[int, float], k: int = 60) -> list:
    """Reorder by fusing the incoming order with one leg's scores.

    Rank-based rather than score-based, and not as a preference: the signals
    being fused here measure cosines and seconds, and there is no weighting that
    makes those commensurable. Positions are unit-free.

    A candidate the leg could not score keeps its exact position, and the scored
    ones are permuted only among the slots they already occupied. Absent is not
    zero: plain RRF would give an unscored candidate one term where its rivals
    get two, so a leg that covers half the index would demote the other half for
    being invisible to it rather than for ranking badly. Thin coverage must not
    rewrite an order the signal had no opinion about.
    """
    incoming = {row[0]: rank for rank, row in enumerate(rows, start=1)}
    scored = [r for r in rows if r[0] in scores]
    if not scored:
        return list(rows)

    by_new = sorted(scored, key=lambda r: -scores[r[0]])
    fresh = {row[0]: rank for rank, row in enumerate(by_new, start=1)}
    ranked = sorted(scored, key=lambda r: (
        -(1.0 / (incoming[r[0]] + k) + 1.0 / (fresh[r[0]] + k)), incoming[r[0]]))

    out = list(rows)
    for slot, winner in zip((i for i, r in enumerate(rows) if r[0] in scores),
                            ranked):
        out[slot] = winner
    return out


def time_bounds(req):
    def convert(value):
        if value is None:
            return None
        return value.replace(tzinfo=None) if req.clock == "capture" else value.astimezone(timezone.utc)

    since, until = convert(req.since), convert(req.until)
    if since and until and since > until:
        raise SearchError(422, "invalid_search", "The start must precede the end.")
    return since, until


def sources(conn, req):
    selected = req.source_keys if req.source_keys is not None else req.streams or None
    if not req.stream_groups:
        return selected
    rows = conn.execute(GROUPS + " WHERE name = ANY(%s)", (req.stream_groups,)).fetchall()
    if set(req.stream_groups) != {r["name"] for r in rows}:
        raise SearchError(422, "invalid_group", "Unknown stream group.")
    members = {s for row in rows for s in row["members"]}
    return sorted(members) if selected is None else [s for s in selected if s in members]


def bounds(expr, since, until):
    return (" AND " + expr + " >= %(since)s" if since else "") + (
        " AND " + expr + " <= %(until)s" if until else "")


def ranked_rows(conn, req, result, limit, scene=None):
    since, until = time_bounds(req)
    params = dict(model_params(result.model), vector=json.dumps(result.vector, allow_nan=False),
                  sources=sources(conn, req), since=since, until=until, limit=limit)
    track_clock = {"recorded": "ta.recorded_at", "ingest": "ta.best_ts",
                   "capture": "(sr.capture_start + ta.media_ts * interval '1 second')"}[req.clock]
    eligible = f"""
        SELECT tr.run_id AS job_id, tr.track_key, tr.crop_revision AS revision, ta.class AS object_class,
               ta.stream_id AS source_key, ta.crop_path AS snapshot_key, sr.url AS storage_key,
               ta.media_ts AS media_offset_sec, ta.recorded_at, tr.embedding <=> %(vector)s::halfvec AS distance
        {CURRENT}
        AND (%(sources)s::text[] IS NULL OR ta.stream_id = ANY(%(sources)s))
        {bounds(track_clock, since, until)}
    """
    if scene is None:
        query = eligible + " ORDER BY distance, job_id, track_key LIMIT %(limit)s"
    else:
        scene_clock = {"recorded": "w.recorded_at", "ingest": "w.wall_ts", "capture": "w.capture_ts"}[req.clock]
        params.update(scene_model=scene[0], text_vector=json.dumps(scene[1], allow_nan=False))
        covers = """w.run_id = e.job_id AND w.stream_id=e.source_key
                     AND coalesce(w.media_ts,w.clip_start) <= e.media_offset_sec
                     AND coalesce(w.media_ts,w.clip_start)+(w.clip_end-w.clip_start) > e.media_offset_sec"""
        query = f"""
            WITH eligible AS ({eligible}), top_clips AS (
                SELECT w.run_id, w.stream_id, w.media_ts, w.clip_start, w.clip_end
                FROM clip_vectors w
                WHERE w.model_id = %(scene_model)s AND w.embedding IS NOT NULL
                  {bounds(scene_clock, since, until)}
                  AND EXISTS (SELECT 1 FROM eligible e WHERE {covers})
                ORDER BY w.embedding <=> %(text_vector)s::vector, w.run_id, w.window_sequence
                LIMIT %(limit)s
            )
            SELECT e.*, (SELECT count(*) FROM top_clips) AS clip_count FROM eligible e
            WHERE EXISTS (SELECT 1 FROM top_clips w WHERE {covers})
            ORDER BY e.distance, e.job_id, e.track_key LIMIT %(limit)s
        """
    return conn.execute(query, params).fetchall()


def rerank(conn, hits, scene):
    # Only clips covering the actual matched crop in the same run can vote.
    rows = conn.execute(
        """SELECT candidate.ordinality AS idx, 1 - (clip.embedding <=> %s::vector) AS score
           FROM unnest(%s::uuid[], %s::float8[]) WITH ORDINALITY AS candidate(job_id, pos, ordinality)
           JOIN LATERAL (
               SELECT w.embedding FROM clip_vectors w
               WHERE w.run_id = candidate.job_id AND w.model_id = %s AND w.embedding IS NOT NULL
                 AND coalesce(w.media_ts,w.clip_start) <= candidate.pos
                 AND coalesce(w.media_ts,w.clip_start)+(w.clip_end-w.clip_start) > candidate.pos
               ORDER BY abs(coalesce(w.media_ts,w.clip_start)+(w.clip_end-w.clip_start)/2 - candidate.pos), w.window_sequence LIMIT 1
           ) clip ON true""",
        (json.dumps(scene[1], allow_nan=False), [h["job_id"] for h in hits],
         [h["media_offset_sec"] for h in hits], scene[0]),
    ).fetchall()
    scores = {r["idx"]: r["score"] for r in rows if r["score"] is not None and math.isfinite(r["score"])}
    return [hit for _, hit in _reorder_rrf(list(enumerate(hits, start=1)), scores)]


def rank(database, media, req, result, scene):
    scene_first = scene is not None and req.ranking_order == "scene_first"
    limit = min(MAX_RESULTS_SCANNED, req.top_k * 5)
    with database.connect() as conn:
        while True:
            rows = ranked_rows(conn, req, result, limit, scene if scene_first else None)
            hits = []
            for row in rows:
                try:
                    if not all(media.resolve(row[k]).is_file() for k in ("snapshot_key", "storage_key")):
                        continue
                except (OSError, ValueError):
                    continue
                if row["distance"] is None or not math.isfinite(row["distance"]):
                    continue
                hits.append(row)
                if (not scene or scene_first) and len(hits) == req.top_k:
                    break
            if not scene_first or len(hits) >= req.top_k or limit >= MAX_RESULTS_SCANNED or not rows:
                break
            if rows[0]["clip_count"] < limit and len(rows) < limit:
                break
            limit = min(MAX_RESULTS_SCANNED, limit * 2)
        if rows and not hits and not all((media.root / folder).is_dir() for folder in ("crops", "recordings")):
            raise SearchError(503, "media_unavailable", "Recording storage is unavailable.")
        if scene and not scene_first and hits:
            hits = rerank(conn, hits, scene)
        return hits[:req.top_k]
