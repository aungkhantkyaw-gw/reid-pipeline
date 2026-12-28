-- Called only inside the schema install transaction, after locking the legacy tables.
ALTER TABLE legacy_import_job ADD COLUMN IF NOT EXISTS active_reid_models jsonb;
ALTER TABLE legacy_recording ADD COLUMN IF NOT EXISTS capture_start timestamp;
ALTER TABLE legacy_track ADD COLUMN IF NOT EXISTS details jsonb;
ALTER TABLE legacy_track_crop ADD COLUMN IF NOT EXISTS height_px integer;
ALTER TABLE legacy_track_crop ADD COLUMN IF NOT EXISTS snapshot_sha256 text;
ALTER TABLE legacy_track_crop ADD COLUMN IF NOT EXISTS best_ts timestamptz;
ALTER TABLE legacy_clip_window ADD COLUMN IF NOT EXISTS wall_ts timestamptz;
ALTER TABLE legacy_clip_window ADD COLUMN IF NOT EXISTS scene_model text;
ALTER TABLE legacy_clip_window ADD COLUMN IF NOT EXISTS scene_vector halfvec;

INSERT INTO stream_runs (run_id,stream_id,url,is_file,started_at,recording_id,content_identity,
                         recorded_start,duration_sec,capture_start)
SELECT j.id,r.source_key,r.storage_key,true,j.created_at,r.id,r.content_identity,
       r.recorded_start,r.duration_sec,r.capture_start
FROM legacy_recording r JOIN legacy_import_job j ON j.recording_id=r.id;

INSERT INTO recording_imports (id,source_id,pipeline_key,completed,completed_at,checkpoint_seq,
    checkpoint_end,resume_state,state,claim_generation,active_reid_models,
    failure_code,failure_message,created_at,updated_at)
SELECT j.id,j.id::text,j.pipeline_identity::text,j.recording_indexed,
       CASE WHEN j.recording_indexed THEN j.updated_at END,coalesce(cp.sequence,0),cp.offset_sec,
       cp.state,j.state,j.claim_generation,coalesce(j.active_reid_models,
       CASE WHEN j.active_reid_model_identity IS NOT NULL THEN
         jsonb_build_object('person',j.active_reid_model_identity,'car',j.active_reid_model_identity,
                            'truck',j.active_reid_model_identity,'bus',j.active_reid_model_identity) END),
       j.failure_code,j.failure_message,j.created_at,j.updated_at
FROM legacy_import_job j LEFT JOIN legacy_recording_checkpoint cp ON cp.job_id=j.id;

INSERT INTO recording_times (source_id,start_utc,end_utc,provenance,frame_clock)
SELECT run_id::text,recorded_start,recorded_start+duration_sec*interval '1 second','operator',true
FROM stream_runs WHERE recorded_start IS NOT NULL AND duration_sec > 0;

INSERT INTO clip_vectors (run_id,stream_id,wall_ts,stream_ts,clip_start,clip_end,media_ts,
                          window_sequence,model_id,embedding,recorded_at,capture_ts)
SELECT w.job_id,r.stream_id,coalesce(w.wall_ts,r.started_at),w.start_sec,w.start_sec,w.end_sec,w.start_sec,
       w.window_sequence,w.scene_model,w.scene_vector::vector,
       r.recorded_start+w.start_sec*interval '1 second',r.capture_start+w.start_sec*interval '1 second'
FROM legacy_clip_window w JOIN stream_runs r ON r.run_id=w.job_id;

INSERT INTO clip_cv (clip_id,run_id,stream_id,wall_ts,counts,classes,zones,track_ids,model_id,
                     detect_fps,detection_metadata)
SELECT v.id,v.run_id,v.stream_id,v.wall_ts,coalesce(m->'confirmed_tracks_by_class','{}'),
       ARRAY(SELECT jsonb_array_elements_text(m->'classes')),m->'zone_counts',
       ARRAY(SELECT jsonb_array_elements_text(m->'track_ids')::bigint),
       coalesce(m#>>'{detector,artifact}','unknown'),coalesce((m->>'detect_fps')::real,2),m
FROM clip_vectors v JOIN (SELECT job_id,window_sequence,detection_metadata AS m FROM legacy_clip_window) w
ON v.run_id=w.job_id AND v.window_sequence=w.window_sequence;

INSERT INTO tracks (run_id,track_key,stream_id,class,first_ts,last_ts,frames,zones,path,model_id,
                    first_pts,last_pts,recorded_start,recorded_end)
SELECT r.run_id,t.track_key,r.stream_id,t.object_class,
       coalesce(to_timestamp((t.details->>'first_wall')::float8),r.started_at),
       coalesce(to_timestamp((t.details->>'last_wall')::float8),r.started_at),
       coalesce((t.details->>'hits')::int,1),ARRAY(SELECT jsonb_array_elements_text(t.details->'zones')),
       t.details->'path',coalesce(j.pipeline_identity#>>'{detector,artifact}','unknown'),t.first_sec,t.last_sec,
       r.recorded_start+t.first_sec*interval '1 second',r.recorded_start+t.last_sec*interval '1 second'
FROM legacy_track t JOIN stream_runs r ON r.run_id=t.tracking_run_id JOIN legacy_import_job j ON j.id=r.run_id;

INSERT INTO track_appearance (run_id,track_key,stream_id,class,best_ts,crop_px,crop_path,media_ts,
                              recorded_at,crop_revision,area_pixels,snapshot_sha256)
SELECT r.run_id,t.track_key,r.stream_id,t.object_class,coalesce(c.best_ts,r.started_at),
       coalesce(c.height_px,0),c.snapshot_key,c.media_offset_sec,
       r.recorded_start+c.media_offset_sec*interval '1 second',c.revision,c.area_pixels,c.snapshot_sha256
FROM legacy_track t JOIN legacy_track_crop c ON c.track_id=t.id AND c.revision=t.current_crop_revision
JOIN stream_runs r ON r.run_id=t.tracking_run_id;

INSERT INTO track_reid (run_id,track_key,crop_path,crop_px,crop_revision,reid_kind,
                        embedding,model_id,checkpoint_sha256,preprocess_version,status,error_code)
SELECT a.run_id,a.track_key,a.crop_path,a.crop_px,a.crop_revision,
       CASE WHEN a.class='person' THEN 'person' WHEN a.class IN ('bus','truck','car') THEN 'vehicle' END,
       o.vector,o.model_identity,o.checkpoint_identity,o.preprocess_version,
       coalesce(o.state,CASE WHEN a.class IN ('person','bus','truck','car') THEN 'pending' ELSE 'skipped' END),
       CASE WHEN a.class NOT IN ('person','bus','truck','car') THEN 'unsupported_class' ELSE o.failure_code END
FROM track_appearance a JOIN recording_imports j ON j.id=a.run_id
JOIN legacy_track t ON t.tracking_run_id=a.run_id AND t.track_key=a.track_key
LEFT JOIN legacy_identity_outcome o ON o.track_id=t.id AND o.crop_revision=a.crop_revision
  AND o.model_identity=coalesce(j.active_reid_models->>a.class,j.active_reid_models->>'*')
  AND o.model_family=CASE WHEN a.class='person' THEN 'person' ELSE 'vehicle' END;
