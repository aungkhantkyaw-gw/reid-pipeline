import assert from "node:assert/strict";
import test from "node:test";
import { jobProgress, loadJob, submitRecording } from "../app/import-client.mjs";

test("TC1 sends the selected file, source and actual start and reads the accepted job", async () => {
  const file = new File(["fixture"], "camera.mp4", { type: "video/mp4" });
  const result = await submitRecording(file, " west ", "2026-12-21T14:00:00+01:00", async (url, request) => {
    assert.equal(url, "/api/v1/imports");
    assert.equal(request.method, "POST");
    assert.equal(request.body.get("source_key"), "west");
    assert.equal(request.body.get("recorded_start"), "2026-12-21T13:00:00.000Z");
    assert.equal(request.body.get("file").name, "camera.mp4");
    assert.equal(await request.body.get("file").text(), "fixture");
    return Response.json({ job_id: "job-123", recording_id: "recording-456", state: "queued" }, { status: 202 });
  });
  assert.equal(result.job_id, "job-123");
});

test("TC8 polls the chosen job and renders its durable progress values", async () => {
  const job = await loadJob("job-123", async (url, options) => {
    assert.equal(url, "/api/v1/imports/job-123");
    assert.equal(options.cache, "no-store");
    return Response.json({
      job_id: "job-123",
      state: "incomplete",
      last_committed_offset: 11.5,
      counts: { pending: 2, searchable: 3, failed: 1, skipped: 4 },
      failure: { code: "recording_index_failed", message: "Detection failed." },
    });
  });
  const projected = jobProgress(job);
  assert.equal(projected.state, "incomplete");
  assert.equal(projected.seconds, 11.5);
  assert.deepEqual(Object.fromEntries(projected.counts), { pending: 2, searchable: 3, failed: 1, skipped: 4 });
  assert.equal(projected.error, "Detection failed.");
});
