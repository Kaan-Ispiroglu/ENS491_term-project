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

// 1. New map → dimensions → build → map → gap report → challenge.
await page.goto(BASE + '/new');
await page.fill('#topic', 'Heat-pump retrofits in social housing');
await page.click('text=Grant proposal');
await page.click('button:has-text("Propose dimensions")');
await page.waitForURL(/\/scope$/);
await page.fill('input[aria-label="Add a value to Approach"]', 'Field trial');
await page.click('form.value-add >> nth=0 >> button');
await shot('1-scope');
await page.click('button:has-text("Build the map")');
await page.waitForURL(/\/build$/);
await page.waitForTimeout(6000);
await shot('2-build-running');
await page.waitForSelector('text=Open the map', { timeout: 20000 });
await page.click('text=Open the map');
await page.waitForSelector('.fm-cell');
await page.waitForTimeout(1000);
await shot('3-map');
await page.click('.gaprow >> nth=0');
await page.click('button:has-text("Challenge")');
await page.fill('#doi', '10.1000/xyz123');
await page.click('button:has-text("Check this paper")');
await page.waitForTimeout(3000);
await shot('4-report');

// 2. Assistant on a map and on a gap report.
async function ask(q) {
  await page.fill('.as-input textarea', q);
  await page.keyboard.press('Enter');
  await page.waitForTimeout(1000);
}
await page.goto(BASE + '/p/hallucination-detection');
await page.waitForTimeout(800);
await page.click('.as-launch');
await page.click('.as-suggest button >> nth=0');
await page.waitForTimeout(1000);
await ask('Compare by language');
await ask('Show only conflicting findings');
await ask('what is the weather in Istanbul?');
await shot('5-assistant-map');
await page.goto(BASE + '/p/hallucination-detection/gaps/h1');
await page.click('.as-launch');
await ask('What does the percentage mean?');
await ask('Has anyone done this already?');
await shot('6-assistant-gap');

await browser.close();
console.log(`Screenshots in ${OUT}`);
if (errors.length) {
  console.error('Console errors:\n' + errors.join('\n'));
  process.exit(1);
}
console.log('No console errors.');
