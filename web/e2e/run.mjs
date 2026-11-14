// End-to-end smoke test for the demo UI.
//
//   npm run dev            (in another terminal)
//   npm run e2e            screenshots land in web/e2e/shots/
//
// Uses playwright-core with an existing Chromium. Set CHROME_PATH if the
// browser is not found, e.g. ~/.cache/ms-playwright/chromium-*/chrome-linux64/chrome
// (run `npx playwright install chromium` once to get one).

import { chromium } from 'playwright-core';
import { existsSync, mkdirSync, readdirSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';

const BASE = process.env.BASE_URL ?? 'http://localhost:5173';
const OUT = new URL('./shots/', import.meta.url).pathname;
mkdirSync(OUT, { recursive: true });

function findChrome() {
  if (process.env.CHROME_PATH) return process.env.CHROME_PATH;
  const root = join(homedir(), '.cache', 'ms-playwright');
  if (!existsSync(root)) return undefined;
  const dir = readdirSync(root).find((d) => /^chromium-\d+$/.test(d));
  const bin = dir && join(root, dir, 'chrome-linux64', 'chrome');
  return bin && existsSync(bin) ? bin : undefined;
}

const browser = await chromium.launch({ executablePath: findChrome() });
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
const errors = [];
page.on('pageerror', (e) => errors.push(String(e)));
page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
const shot = (name) => page.screenshot({ path: OUT + name + '.png' });

// 1. New map: guided conversation → summary → build → map → gap report → challenge.
await page.goto(BASE + '/new');
await page.click('.chip >> nth=3');
await shot('0-new-topic');
await page.click('button:has-text("Start")');
await page.waitForSelector('.qcard', { timeout: 15000 });
async function pick(label) {
  await page.click(`.qcard .qopt:has-text("${label}")`);
  await page.click('.qcard .btn-primary');
}
// 1 of 5: scope (use "Something else…" once)
await page.waitForSelector('.qcard:has-text("1 of 5")');
await page.click('.qcard .qopt-other');
await page.fill('.qcard .qopt-input', 'Heat-pump retrofits in UK social housing');
await shot('1a-question');
await page.keyboard.press('Enter');
// 2 of 5: goal (number key + Enter)
await page.waitForSelector('.qcard:has-text("2 of 5")');
await page.keyboard.press('2');
await page.keyboard.press('Enter');
// 3 of 5: window
await page.waitForSelector('.qcard:has-text("3 of 5")');
await pick('The last 5 years');
// 4 of 5: dimensions (keep the preselected ones)
await page.waitForSelector('.qcard:has-text("4 of 5")');
await page.click('.qcard .btn-primary');
// 5 of 5: exclusions, skip
await page.waitForSelector('.qcard:has-text("5 of 5")');
await page.click('.qcard button:has-text("Skip")');
await page.waitForSelector('.summary');
// Change an earlier answer once: the goal.
await page.click('button[aria-label^="Change answer: What is the map for"]');
await page.waitForSelector('.qcard:has-text("2 of 5")');
await page.click('.qcard .qopt:has-text("A related-work section")');
await page.click('.qcard .btn-primary');
// Later questions were discarded and are asked again.
await page.waitForSelector('.qcard:has-text("3 of 5")');
await page.click('.qcard .btn-primary');
await page.waitForSelector('.qcard:has-text("4 of 5")');
await page.click('.qcard .btn-primary');
await page.waitForSelector('.qcard:has-text("5 of 5")');
await page.click('.qcard button:has-text("Skip")');
await page.waitForSelector('.summary:has-text("related-work section")');
await shot('1-summary');
await page.click('button:has-text("Build the map")');
await page.waitForURL(/\/build$/);
await page.waitForTimeout(6000);
await shot('2-build-running');
await page.waitForSelector('text=Open the map', { timeout: 20000 });
await page.click('text=Open the map');
await page.waitForSelector('.fm-cell');
await page.waitForTimeout(1000);
await shot('3-map');
await page.waitForSelector('[data-testid="title-only-note"]:has-text("placed from their titles because no abstract is available")');
await page.click('.gaprow >> nth=0');
await page.click('button:has-text("Challenge")');
await page.fill('#doi', '10.1000/xyz123');
await page.click('button:has-text("Check this paper")');
await page.waitForTimeout(3000);
await shot('4-report');

// 1b. Manual setup path still works.
await page.goto(BASE + '/new');
await page.click('text=Skip to manual setup');
await page.waitForURL(/\/new\/manual$/);
await page.fill('#topic', 'Heat-pump retrofits in social housing');
await page.click('button:has-text("Propose dimensions")');
await page.waitForURL(/\/scope$/);
await shot('1b-manual-scope');

// 2. Assistant on a map and on a gap report.
async function ask(q) {
  await page.fill('.as-input textarea', q);
  await page.keyboard.press('Enter');
  await page.waitForTimeout(1000);
}
await page.goto(BASE + '/p/hallucination-detection');
await page.waitForTimeout(800);
await page.click('.as-launch');
await page.click('.as-intro .qr-chip >> nth=0');
await page.waitForTimeout(1000);
// A follow-up chip under the answer asks the next question in one click.
await page.click('.msg-assistant >> nth=-1 >> .qr-chip >> nth=0');
await page.waitForTimeout(1000);
// "compare" without dimensions: the assistant asks back with a clickable card.
await ask('compare');
await page.click('.as-body .qcard .qopt >> nth=0');
await page.click('.as-body .qcard button:has-text("Answer")');
await page.waitForTimeout(1000);
await ask('Compare by language');
await ask('Show only conflicting findings');
await ask('what is the weather in Istanbul?');
await shot('5-assistant-map');
await page.goto(BASE + '/p/hallucination-detection/gaps/h1');
await page.click('.as-launch');
await ask('What does the likelihood label mean?');
await ask('Has anyone done this already?');
await shot('6-assistant-gap');

await browser.close();
console.log(`Screenshots in ${OUT}`);
if (errors.length) {
  console.error('Console errors:\n' + errors.join('\n'));
  process.exit(1);
}
console.log('No console errors.');
