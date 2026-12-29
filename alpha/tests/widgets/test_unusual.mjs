// The Home "Unusual now" widget on fake table answers.
// Why: it only sorts and draws `alpha_unusual_pct` and `alpha_unusual_like`; each test feeds one
// exact shape and checks the order, the words, and that a missing table says how to make one.
import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDash, runWidget } from './harness.mjs';
import { answers, tableOf } from './fixtures.mjs';

const board = JSON.parse(fs.readFileSync(process.env.ALPHA_BOARD_JSON, 'utf8'));
const code = board.widgets.find((w) => w.id === 'alpha-home-unusual').code;
const plain = (v) => JSON.parse(JSON.stringify(v));
const texts = (r) => r.draws.filter((d) => d.kind === 'text').map((d) => d.args[0]);
const PCT = '/api/data/alpha_unusual_pct/rows';
const LIKE = '/api/data/alpha_unusual_like/rows';

test('it draws the most unusual market first, each with its own last bar', async () => {
  const { draws, error } = await runWidget(loadDash({
    ...answers,
    [PCT]: tableOf([{ time: '2026-12-04', aapl: 20, msft: 90, spy: 90, btc_usd: null },
      { time: '2026-12-06', aapl: null, msft: null, spy: null, btc_usd: 55 }]),
    [LIKE]: tableOf([{ time: '2026-12-04', aapl: 0.9, msft: 0.8, spy: 0.7, btc_usd: null },
      { time: '2026-12-06', aapl: null, msft: null, spy: null, btc_usd: 0.85 }]),
  }), code);
  assert.equal(error, null);
  const tables = draws.filter((d) => d.kind === 'table');
  assert.equal(tables.length, 1);
  assert.deepEqual(plain(tables[0].args[0]).map((r) => [r.market, r.percentile, r.likeness, r.last]), [
    ['SPY', 90, 0.7, '2026-12-04'],
    ['MSFT', 90, 0.8, '2026-12-04'],
    ['BTC/USD', 55, 0.85, '2026-12-06'],
    ['AAPL', 20, 0.9, '2026-12-04'],
  ]);
  assert.deepEqual(plain(tables[0].args[1].columns.map((c) => c.label)),
    ['Market', 'Percentile', 'Likeness', 'Last bar']);
  assert.ok(texts({ draws }).at(-1).includes('it does not say what follows'));
});

test('only the first ten markets are drawn', async () => {
  const row = { time: '2026-12-04' };
  for (let i = 0; i < 14; i += 1) row['m' + i] = i;
  const { draws, error } = await runWidget(
    loadDash({ ...answers, [PCT]: tableOf([row]), [LIKE]: tableOf([row]) }), code);
  assert.equal(error, null);
  assert.deepEqual(plain(draws.find((d) => d.kind === 'table').args[0].map((r) => r.percentile)),
    [13, 12, 11, 10, 9, 8, 7, 6, 5, 4]);
});

test('with no table it says what is needed and draws no error', async () => {
  const none = (name) => ({ __error: 'no dataset named ' + name });
  const { draws, error } = await runWidget(loadDash(
    { ...answers, [PCT]: none('alpha_unusual_pct'), [LIKE]: none('alpha_unusual_like') }), code);
  assert.equal(error, null);
  assert.deepEqual(texts({ draws }),
    ['No table of unusual shapes yet. It needs the lab, a separate set of packages. The daily scan makes it. To start one now: ALPHA, System, Scan now.']);
});
