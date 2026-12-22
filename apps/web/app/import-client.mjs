async function readResponse(response) {
  const result = await response.json();
  if (!response.ok) {
    throw new Error(result.message ?? "The local import service is unavailable.");
  }
  return result;
}

export function recordingForm(file, sourceKey, recordedStart) {
  const form = new FormData();
  form.set("file", file);
  form.set("source_key", sourceKey.trim());
  if (recordedStart) {
    const instant = new Date(recordedStart);
    if (!Number.isFinite(instant.getTime())) {
      throw new Error("Enter a valid recording start.");
    }
    form.set("recorded_start", instant.toISOString());
  }
  return form;
}

export async function submitRecording(file, sourceKey, recordedStart, request = fetch) {
  const form = recordingForm(file, sourceKey, recordedStart);
  const response = await request("/api/v1/imports", { method: "POST", body: form });
  return readResponse(response);
}

export async function loadJobs(request = fetch, signal) {
  const response = await request("/api/v1/imports", { cache: "no-store", signal });
  return (await readResponse(response)).jobs;
}

export async function loadJob(id, request = fetch, signal) {
  return readResponse(await request("/api/v1/imports/" + encodeURIComponent(id), { cache: "no-store", signal }));
}

export async function loadCapability(request = fetch, signal) {
  const response = await request("/api/v1/capabilities", { cache: "no-store", signal });
  return (await readResponse(response)).import;
}

export function jobProgress(job) {
  return {
    state: job.state,
    stage: job.recording_indexed && job.state === "embedding" ? "Recording indexed · awaiting embeddings" : job.state,
    seconds: job.last_committed_offset,
    counts: Object.entries(job.counts),
    error: job.failure?.message,
  };
}
