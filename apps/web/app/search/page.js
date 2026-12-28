"use client";

import { useState } from "react";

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
      if (!data.candidates.length) throw new Error("No person, car, bus or truck found. Choose another photo.");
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
      for (const field of ["since", "until"]) {
        if (form.get(field)) request[field] = new Date(form.get(field)).toISOString();
      }
      const data = await post("search", { headers: { "Content-Type": "application/json" }, body: JSON.stringify(request) });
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
            <label>Photo · JPEG or PNG<input type="file" accept="image/jpeg,image/png" onChange={upload} /></label>
            {reference && <Candidates reference={reference} selected={selected} choose={choose} />}
            <label>Source identifier<input name="source" placeholder="All sources" maxLength={128} /></label>
            <label>From · local time<input name="since" type="datetime-local" step="1" /></label>
            <label>Through · local time<input name="until" type="datetime-local" step="1" /></label>
            <label>Maximum matches<input name="count" type="number" min="1" max="100" defaultValue="20" required /></label>
            <button type="submit" disabled={selected === null || busy}>{busy ? "Working…" : "Find matches"}</button>
          </fieldset>
          {error && <p role="alert" className="error">{error}</p>}
        </form>
      </section>
      <section className="panel" aria-label="Search results">
        <h2>Matches{hits && " · " + hits.length}</h2>
        <p role="status" className="muted">{!hits ? "Choose a photo and select one object." : hits.length ?
          "Sorted by cosine similarity. Select a match to view the recording." : "No matching recordings in this range."}</p>
        {hits?.map(hit => <Match key={hit.match_id} hit={hit} />)}
      </section>
    </div>
  </main>;
}
