import assert from "node:assert/strict";
import test from "node:test";
import { chromium } from "playwright";

test("TC9 displays the real standalone HTTP job receipt in a browser", async () => {
  const browser = await chromium.launch({ executablePath: process.env.REID_TEST_BROWSER, headless: true });
  try {
    const jobId = process.env.REID_TEST_JOB_ID;
    const response = await fetch(process.env.REID_TEST_API_URL + "/v1/imports/" + jobId);
    assert.equal(response.status, 200);
    const receipt = await response.json();
    assert.equal(receipt.state, "complete");
    assert.equal(receipt.last_committed_offset, 12);
    assert.deepEqual(receipt.counts, { pending: 0, searchable: 1, failed: 0, skipped: 0 });
    const page = await browser.newPage();
    await page.goto(process.env.REID_TEST_BROWSER_URL);
    const progress = page.getByRole("region", { name: "Import progress" });
    await progress.getByText(receipt.job_id).waitFor();
    assert.equal(await progress.getByRole("heading").textContent(), receipt.source_key);
    assert.equal(await progress.locator(".state").textContent(), receipt.state);
    assert.equal(await progress.locator(".muted").textContent(), "Last committed frame · 12.00 seconds");
    const counts = Object.fromEntries(await progress.locator("dl > div").evaluateAll(entries =>
      entries.map(entry => [entry.querySelector("dt").textContent, Number(entry.querySelector("dd").textContent)]),
    ));
    assert.deepEqual(counts, receipt.counts);
  } finally {
    await browser.close();
  }
});
