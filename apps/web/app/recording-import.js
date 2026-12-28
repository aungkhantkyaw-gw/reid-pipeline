"use client";

import { useEffect, useState } from "react";
import { jobProgress, loadCapability, loadJob, loadJobs, submitRecording } from "./import-client.mjs";

function ImportProgress({ job }) {
  const detail = jobProgress(job);
  return (
    <section className="progress" aria-label="Import progress">
      <div className="job-heading">
        <h2>{job.source_key}</h2>
        <span className="state" data-state={detail.state}>{detail.stage}</span>
      </div>
      <p className="job-id">{job.job_id}</p>
      <dl className="counts">
        {detail.counts.map(([name, value]) => (
          <div key={name}><dt>{name}</dt><dd>{value}</dd></div>
        ))}
      </dl>
      <p className="muted">
        {detail.seconds === null ? "Waiting for the first committed window" : "Last committed frame · " + detail.seconds.toFixed(2) + " seconds"}
      </p>
      {detail.error && <p role="alert" className="error">{detail.error}</p>}
    </section>
  );
}

export default function ImportPage() {
  const [capability, setCapability] = useState(null);
  const [jobs, setJobs] = useState([]);
  const [selectedId, selectJob] = useState(null);
  const [receipt, setReceipt] = useState(null);
  const [error, setError] = useState("");
  const [pollError, setPollError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    let timer;
    async function refresh() {
      try {
        const status = await loadCapability(fetch, controller.signal);
        if (controller.signal.aborted) return;
        setCapability(status);
        const recent = await loadJobs(fetch, controller.signal);
        if (controller.signal.aborted) return;
        setJobs(recent);
        if (selectedId && !recent.some(job => job.job_id === selectedId)) {
          const selected = await loadJob(selectedId, fetch, controller.signal);
          if (controller.signal.aborted) return;
          setJobs([selected, ...recent]);
        }
        setPollError("");
      } catch (problem) {
        if (!controller.signal.aborted) setPollError(problem.message);
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(refresh, 2000);
      }
    }
    refresh();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [selectedId]);

  async function submit(event) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setSubmitting(true);
    setError("");
    try {
      const accepted = await submitRecording(form.get("file"), form.get("source_key"), form.get("recorded_start"));
      setReceipt(accepted);
      selectJob(accepted.job_id);
    } catch (problem) {
      setError(problem.message);
    } finally {
      setSubmitting(false);
    }
  }

  async function retry(job) {
    setSubmitting(true);
    setError("");
    try {
      const response = await fetch("/api/v1/imports/" + job.job_id + "/retry", { method: "POST" });
      const updated = await response.json();
      if (!response.ok) throw new Error(updated.message || "Cannot retry this import.");
      setJobs(items => items.map(item => item.job_id === job.job_id ? { ...item, ...updated, failure: null } : item));
    } catch (problem) {
      setError(problem.message);
    } finally {
      setSubmitting(false);
    }
  }

  const selected = jobs.find(job => job.job_id === selectedId) ?? (selectedId ? null : jobs[0]);
  return (
    <main>
      <header>
        <h1>Recording ingestion</h1>
        <p className="muted" role="status">{capability?.available ? "Recording worker ready" : capability?.message ?? "Checking the local worker…"}</p>
      </header>
      <div className="workspace">
        <section aria-labelledby="import-title" className="panel">
          <h2 id="import-title">New import</h2>
          <form onSubmit={submit}>
            <label>Recording file<input name="file" type="file" accept="video/*,.mkv,.ts" required /></label>
            <label>Source identifier<input name="source_key" placeholder="Lobby camera" maxLength={128} required /></label>
            <label>Recording start <span className="muted">(optional, local time)</span><input name="recorded_start" type="datetime-local" step="1" /></label>
            <button type="submit" disabled={submitting || !capability?.available}>{submitting ? "Submitting…" : "Start import"}</button>
            {error && <p className="error" role="alert">{error}</p>}
            {receipt && <p role="status" className="receipt">Accepted job <span className="job-id">{receipt.job_id}</span></p>}
          </form>
        </section>
        <section className="panel" aria-labelledby="jobs-title">
          <h2 id="jobs-title">Imports</h2>
          {pollError && <p className="error" role="alert">{pollError}</p>}
          {jobs.length > 0 ? (
            <label>View import
              <select value={selected?.job_id ?? ""} onChange={event => selectJob(event.target.value)}>
                {!selected && <option value="">Waiting for receipt…</option>}
                {jobs.map(job => <option value={job.job_id} key={job.job_id}>{job.source_key + " · " + job.job_id.slice(0, 8)}</option>)}
              </select>
            </label>
          ) : <p className="muted">No imports available.</p>}
          {selected && <ImportProgress job={selected} />}
          {["incomplete", "stopped"].includes(selected?.state) &&
            <button type="button" disabled={submitting || !capability?.available}
              onClick={() => retry(selected)}>Retry import</button>}
        </section>
      </div>
    </main>
  );
}
