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

test("Import a file and open the selected object's ReID match", async () => {
  const browser = await chromium.launch({ executablePath: process.env.REID_TEST_BROWSER, headless: true });
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(12000);
    await page.goto(process.env.REID_TEST_BROWSER_URL);
    await page.getByText("Recording worker ready").waitFor();
    await page.getByLabel("Recording file").setInputFiles(process.env.REID_TEST_VIDEO);
    await page.getByLabel("Source identifier").fill("Browser camera");
    await page.getByRole("button", { name: "Start import" }).click();
    await page.getByText("Accepted job", { exact: false }).waitFor();
    await page.getByRole("heading", { name: "Browser camera" }).waitFor();
    await page.locator(".state[data-state=complete]").waitFor();
    await page.getByRole("link", { name: "Search" }).click();
    await page.waitForLoadState("networkidle");
    await page.getByLabel("Photo · JPEG or PNG").setInputFiles(process.env.REID_TEST_PHOTO);
    const find = page.getByRole("button", { name: "Find matches" });
    await page.getByRole("button", { name: "Select bus 2" }).waitFor();
    assert.equal(await find.isEnabled(), false);
    await page.getByRole("button", { name: "Select bus 2" }).click();
    await find.click();
    await page.getByText("Browser camera · bus").click();
    await page.waitForFunction(() => document.querySelector("video")?.readyState >= 1);
    assert.equal(await page.locator(".hit").count(), 1);
    assert.equal(await page.locator(".hit img").evaluate(image => image.naturalWidth), 60);
    await page.getByLabel("Scene description").fill("street");
    await find.click();
    await page.getByText("ReID matches reranked by scene.", { exact: false }).waitFor();
    await page.getByLabel("Ranking with scene text").selectOption("scene_first");
    await find.click();
    await page.getByText("ReID matches within selected scenes.", { exact: false }).waitFor();
    assert.equal(await page.locator(".hit").count(), 1);
  } finally {
    await browser.close();
  }
});
