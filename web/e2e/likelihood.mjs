// Checks the TypeScript likelihood against the cases shared with Python:
//   npm run test:likelihood
// The cases (inputs and hand-computed results) are in ../backend/tests/fixtures/likelihood_cases.json;
// backend/tests/test_confidence.py asserts the same table. The TS source is bundled in memory with esbuild
// (already installed with vite), so no dependency is added.

import { build } from 'esbuild';
import { readFileSync } from 'node:fs';

const fixture = JSON.parse(readFileSync(new URL('../../backend/tests/fixtures/likelihood_cases.json', import.meta.url), 'utf8'));
const out = await build({
  entryPoints: [new URL('../src/data/generate.ts', import.meta.url).pathname],
  bundle: true,
  format: 'esm',
  platform: 'node',
  write: false,
});
const gen = await import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);

let failed = 0;
const check = (ok, msg) => {
  if (!ok) {
    failed++;
    console.error('FAIL', msg);
  }
};

for (const c of fixture.cases) {
  const inputs = { ...c.params, expected: c.expected, closingPapers: c.closingPapers };
  const p = gen.likelihoodFromInputs(inputs, c.verdict);
  check(p !== null && Math.abs(p - c.p) < 1e-6, `${c.name}: got ${p}, expected ${c.p}`);
  const gap = { verdict: c.verdict, confidence: { ...inputs, model: 'v2', measured: true, verdict: c.verdict, calibratedOn: 30, p: c.p } };
  const m = gen.measuredP(gap);
  check(m !== null && Math.abs(m - c.p) < 1e-6 && Math.abs(m - gap.confidence.p) < 1e-6, `${c.name}: measuredP ${m}`);
  check(gen.percentOf(m) === c.percent, `${c.name}: percent ${gen.percentOf(m)} vs ${c.percent}`);
  check(gen.bandLabel(gap) === `About ${c.percent}% likely still open`, `${c.name}: label ${gen.bandLabel(gap)}`);
}

// Falls back to the band when the figure is not measured, or the verdict changed since it was computed.
const base = { verdict: 'open', expected: 4.6, confidence: { prior: 0.5, coverage: 0.8, extraction: 0.9, papersChecked: 5 } };
check(gen.measuredP(base) === null && gen.bandLabel(base) === 'Likely still open', 'band without measured parameters');
const stale = { ...base, verdict: 'partial', confidence: { ...base.confidence, model: 'v2', measured: true, verdict: 'open', pi0: 0.5, s: 0.6, f: 0.1 } };
check(gen.measuredP(stale) === null && gen.bandLabel(stale) === 'Uncertain', 'band when verdict changed');
const noLambda = { verdict: 'partial', confidence: { model: 'v2', measured: true, verdict: 'partial', pi0: 0.5, s: 0.6, f: 0.1, lambda: null, expected: 1 } };
check(gen.measuredP(noLambda) === null, 'no number for partial without lambda');

if (failed) process.exit(1);
console.log(`likelihood: ${fixture.cases.length} shared cases and fallbacks agree`);
