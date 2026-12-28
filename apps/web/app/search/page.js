"use client";

import { useEffect, useState } from "react";

async function post(path, options) {
  const response = await fetch("/api/v1/" + path, { method: "POST", ...options });
  const data = await response.json();
  if (!response.ok) throw new Error(data.message ?? "Search is unavailable.");
  return data;
}

function Candidates({ reference, selected, choose }) {
  return <>
    <div className="preview">
      <img src={"/api" + reference.preview_url} alt="Reference photo" />
      {reference.candidates.map(item => {
        const [left, top, right, bottom] = item.box;
        return <button key={item.id} type="button" className="box"
          aria-label={"Select " + item.class + " " + (item.id + 1)}
          aria-pressed={selected === item.id} onClick={() => choose(item.id)}
          style={{ left: left * 100 + "%", top: top * 100 + "%",
            width: (right - left) * 100 + "%", height: (bottom - top) * 100 + "%" }}>
          <span>{item.id + 1}</span>
        </button>;
      })}
    </div>
    <label>Detected object
      <select value={selected ?? ""} required onChange={event => choose(Number(event.target.value))}>
        <option disabled value="">Choose an object</option>
        {reference.candidates.map(item => <option value={item.id} key={item.id}>{item.id + 1} · {item.class}</option>)}
      </select>
    </label>
  </>;
}

function Match({ hit }) {
  const [open, setOpen] = useState(false);
  const [failed, setFailed] = useState(false);
  return <article className="hit">
    <button className="hit-row" aria-expanded={open} onClick={() => setOpen(!open)}>
      <img src={"/api" + hit.snapshot_url} alt={hit.class} onError={() => setFailed(true)} />
      <span><strong>{hit.source_key} · {hit.class}</strong>
        <small>{hit.recorded_at ? new Date(hit.recorded_at).toLocaleString() : "Recording time unknown"}</small>
        <small>{hit.offset_sec.toFixed(2)} s into recording</small></span>
      <span className="similarity">{hit.score.toFixed(3)}</span>
    </button>
    {open && !failed && <video controls playsInline preload="auto"
      src={"/api" + hit.excerpt_url} onError={() => setFailed(true)}
      onLoadedMetadata={event => { event.currentTarget.currentTime = hit.cue_sec; }} />}
    {failed && <p className="error" role="alert">Media unavailable. Run the search again.</p>}
  </article>;
}

export default function SearchPage() {
  const [reference, setReference] = useState(null);
  const [selected, setSelected] = useState(null);
  const [hits, setHits] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const [sceneEnabled, setSceneEnabled] = useState(false);
  const [groups, setGroups] = useState([]);
  const [mode, setMode] = useState("similarity");
  const [clock, setClock] = useState("recorded");

  useEffect(() => {
    const controller = new AbortController();
    let timer;
    async function loadOptions() {
      try {
        const [status, available] = await Promise.all(["capabilities", "stream-groups"].map(async path => {
          const response = await fetch("/api/v1/" + path, { signal: controller.signal });
          return response.ok ? response.json() : null;
        }));
        if (controller.signal.aborted) return;
        setSceneEnabled(Boolean(status?.scene?.available));
        setGroups(available || []);
        if (status && status.import?.code !== "starting" && available) return;
      } catch {
        if (controller.signal.aborted) return;
      }
      timer = setTimeout(loadOptions, 3000);
    }
    loadOptions();
    return () => { controller.abort(); clearTimeout(timer); };
  }, []);

  function choose(id) {
    setSelected(id);
    setHits(null);
    setError("");
  }

  async function upload(event) {
    const file = event.target.files[0];
    setReference(null);
    choose(null);
    if (!file) return;
    setBusy(true);
    try {
      const body = new FormData();
      body.set("photo", file);
      const data = await post("references", { body });
      if (!data.candidates.length) throw new Error("No person, car, bus or truck found. " +
        (data.retry_height ? "Try a photo at least " + data.retry_height + " px tall." : "Choose another photo."));
      setReference(data);
      if (data.candidates.length === 1) choose(data.candidates[0].id);
    } catch (problem) {
      setError(problem.message);
    } finally {
      setBusy(false);
      event.target.value = "";
    }
  }

  async function search(event) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setError("");
    setHits(null);
    setBusy(true);
    try {
      const request = { reference_id: reference.reference_id, candidate_id: selected, top_k: Number(form.get("count")) };
      const source = form.get("source").trim();
      if (source) request.source_keys = [source];
      request.clock = clock;
      if (form.get("group")) request.stream_groups = [form.get("group")];
      if (sceneEnabled && form.get("scene")?.trim()) {
        request.scene_text = form.get("scene").trim();
        request.ranking_order = form.get("ranking");
      }
      for (const field of ["since", "until"]) {
        if (form.get(field)) request[field] = clock === "capture" ? form.get(field) : new Date(form.get(field)).toISOString();
      }
      const data = await post("search", { headers: { "Content-Type": "application/json" }, body: JSON.stringify(request) });
      setMode(data.effective_mode);
      setHits(data.matches);
    } catch (problem) {
      setError(problem.message);
    } finally {
      setBusy(false);
    }
  }

  return <main>
    <header><h1>Search by photo</h1><p className="muted">Find similar people or vehicles in imported recordings.</p></header>
    <div className="workspace">
      <section className="panel">
        <h2>Reference</h2>
        <form onSubmit={search}>
          <fieldset disabled={busy}>
            <label>Photo · JPEG or PNG · up to 5 MiB<input type="file" accept="image/jpeg,image/png" onChange={upload} /></label>
            {reference && <Candidates reference={reference} selected={selected} choose={choose} />}
            {sceneEnabled && <>
              <label>Scene description<input name="scene" placeholder="Optional, e.g. a busy street" maxLength={4096} /></label>
              <label>Ranking with scene text<select name="ranking">
                <option value="reid_first">ReID first · rerank by scene</option>
                <option value="scene_first">Scene first · match within clips</option>
              </select></label>
            </>}
            {groups.length > 0 && <label>Source group<select name="group">
              <option value="">All groups</option>
              {groups.map(group => <option key={group.name} value={group.name}>{group.name}</option>)}
            </select></label>}
            <label>Source identifier<input name="source" placeholder="All sources" maxLength={128} /></label>
            <label>Time filter<select name="clock" value={clock} onChange={event => setClock(event.target.value)}>
              <option value="recorded">Recording time</option>
              <option value="capture">Capture time from filename</option>
              <option value="ingest">Ingestion time</option>
            </select></label>
            <label>From · {clock === "capture" ? "camera" : "local"} time<input name="since" type="datetime-local" step="1" /></label>
            <label>Through · {clock === "capture" ? "camera" : "local"} time<input name="until" type="datetime-local" step="1" /></label>
            <label>Maximum matches<input name="count" type="number" min="1" max="100" defaultValue="20" required /></label>
            <button type="submit" disabled={selected === null || busy}>{busy ? "Working…" : "Find matches"}</button>
          </fieldset>
          {error && <p role="alert" className="error">{error}</p>}
        </form>
      </section>
      <section className="panel" aria-label="Search results">
        <h2>Matches{hits && " · " + hits.length}</h2>
        <p role="status" className="muted">{!hits ? "Choose a photo and select one object." : hits.length ?
          ({ similarity: "Sorted by cosine similarity.", reid_first: "ReID matches reranked by scene.",
            scene_first: "ReID matches within selected scenes." }[mode] + " Select a match to view the recording.") : "No matching recordings in this range."}</p>
        {hits?.map(hit => <Match key={hit.match_id} hit={hit} />)}
      </section>
    </div>
  </main>;
}
