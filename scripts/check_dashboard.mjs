import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [modulePath, deliveryPath = "delivery", previewPath = "outputs/verification"] = process.argv.slice(2);
const require = createRequire(import.meta.url);
const { chromium } = require(modulePath || "playwright");
const browser = await chromium.launch({ headless: true, executablePath: process.env.PORT_RESEARCH_CHROMIUM });
const dashboard = resolve(deliveryPath, "dashboard/index.html");
const presentation = resolve(deliveryPath, "presentation.html");
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 920 } });
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto(pathToFileURL(dashboard).href);
  assert.match(await page.locator("#count").textContent(), /matching results/);
  assert.match(await page.locator("main").textContent(), /Elapsed time alone reached mean AP/);
  assert.match(await page.locator("#policy").textContent(), /episode closure/);
  const startingCount = await page.locator("#rows tr").count();
  assert(startingCount > 1);
  await page.getByLabel("Model").selectOption("logistic_residual");
  assert((await page.locator("#rows tr").count()) < startingCount);
  assert.equal(await page.locator("#rows tr").count(), 3);
  await page.getByLabel("Scenario").selectOption("dropout");
  assert.match(await page.locator("#rows").textContent(), /dropout/);
  const reading = page.locator("#real-values");
  assert.match(await reading.textContent(), /Observed .* Expected .* Residual .* Fault score/);
  assert.match(await reading.textContent(), /Faulty/);
  const slider = page.locator("#real-position");
  await slider.fill(await slider.getAttribute("max"));
  assert.match(await reading.textContent(), /Normal/);
  await page.locator("#zenodo summary").click();
  const play = page.locator("#zenodo").getByRole("button", { name: "Play animation" });
  await play.click();
  await page.locator("#zenodo details img").evaluate(image => image.decode());
  await page.getByRole("button", { name: "Stop animation" }).click();
  assert.equal(await page.locator("details img").count(), 0);
  await page.screenshot({ path: join(previewPath, "dashboard_desktop.png"), fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
  await page.screenshot({ path: join(previewPath, "dashboard_mobile.png"), fullPage: true });
  await page.goto(pathToFileURL(presentation).href);
  const slideCount = await page.locator("main > section").count();
  assert(slideCount >= 12);
  await page.getByRole("button", { name: "Next" }).click();
  assert.equal(await page.locator("#position").textContent(), `2 / ${slideCount}`);
  await page.keyboard.press("ArrowRight");
  assert.equal(await page.locator("#position").textContent(), `3 / ${slideCount}`);
  const review = (await page.locator("main section h1").allTextContents()).indexOf("The controls limit the warning claim") + 1;
  for (let slide = 4; slide <= review; slide++) await page.keyboard.press("ArrowRight");
  assert.equal(await page.locator("section:not([hidden]) h1").textContent(), "The controls limit the warning claim");
  await page.locator("section:not([hidden]) img").evaluate(image => image.decode());
  await page.keyboard.press("ArrowRight");
  assert.equal(await page.locator("section:not([hidden]) h1").textContent(), "Warning replay includes healthy episode tails");
  assert.equal(errors.length, 0, errors.join("\n"));
  const checks = { status: "passed", dashboard_sha256: createHash("sha256").update(await readFile(dashboard)).digest("hex"),
    presentation_sha256: createHash("sha256").update(await readFile(presentation)).digest("hex"),
    slide_count: slideCount };
  await writeFile(join(previewPath, "browser_result.json"), JSON.stringify(checks, null, 2) + "\n");
  console.log("Offline dashboard filters, animation controls, mobile width and slide navigation passed.");
} finally {
  await browser.close();
}
