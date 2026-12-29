// The Home volatility widget on fake table answers.
// Why: it only draws what `alpha_vol_ann`, `alpha_vol_pct`, `alpha_vol_state` and `alpha_universe`
// hold; each test feeds one exact shape and checks what is drawn, and that a missing table says
// how to make one.
import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDash, runWidget } from './harness.mjs';
import { answers as shared, tableOf } from './fixtures.mjs';

const board = JSON.parse(fs.readFileSync(process.env.ALPHA_BOARD_JSON, 'utf8'));
const code = board.widgets.find((w) => w.id === 'alpha-home-vol').code;
// The shared universe holds two markets; this widget's fixtures have three, so this file brings
// its own universe.
const answers = {
  ...shared,
  '/api/data/alpha_universe/rows': tableOf([{ time: '2026-12-07', aapl: 1, msft: 1, btc_usd: 3 }]),
};
const plain = (v) => JSON.parse(JSON.stringify(v));
const texts = (r) => r.draws.filter((d) => d.kind === 'text').map((d) => d.args[0]);

test('10: it draws the percentile bars highest first with a tone, and the table with the state word', async () => {
  const { draws, error } = await runWidget(loadDash(answers), code);
  assert.equal(error, null);
  const bars = draws.filter((d) => d.kind === 'bars');
  assert.equal(bars.length, 1);
  // `plain` turns a missing tone into null; a tone key must not exist for MSFT at all.
  assert.deepEqual(plain(bars[0].args[0].map((b) => [b.label, b.value, b.tone ?? null])), [
    ['AAPL', 97, 'down'],
    ['MSFT', 50, null],
    ['BTC/USD', 10, 'up'],
  ]);
  assert.ok(!('tone' in bars[0].args[0][1]));
  const tables = draws.filter((d) => d.kind === 'table');
  assert.equal(tables.length, 1);
  const rows = plain(tables[0].args[0]);
  assert.deepEqual(rows.map((r) => [r.market, r.cls, r.vol, r.pct, r.state, r.last]), [
    ['AAPL', 'Stock', 31.2, 97, 'extreme', '2026-12-04'],
    ['MSFT', 'Stock', 18.0, 50, 'normal', '2026-12-04'],
    ['BTC/USD', 'Crypto', 45.5, 10, 'low', '2026-12-04'],
  ]);
  const columns = tables[0].args[1].columns;
  assert.deepEqual(plain(columns.map((c) => c.label)),
    ['Market', 'State', 'Class', 'Volatility % a year', 'Percentile', 'Last bar']);
  assert.equal(columns[3].decimals, 1);
  assert.equal(columns[4].decimals, 0);
  const last = texts({ draws }).at(-1);
  assert.ok(last.includes('Realised volatility of the last 21 bars, against the same market\'s last 3 years.'));
  for (const gone of ['no tested edge', 'Last completed bar', 'Bars are UTC']) assert.ok(!last.includes(gone), gone);
});

test('10b: a market with no percentile yet is left out', async () => {
  const gap = { ...answers };
  gap['/api/data/alpha_vol_pct/rows'] = tableOf([{ time: '2026-12-04', aapl: 97, msft: null, btc_usd: 10 }]);
  const { draws, error } = await runWidget(loadDash(gap), code);
  assert.equal(error, null);
  assert.deepEqual(plain(draws.find((d) => d.kind === 'bars').args[0].map((b) => b.label)), ['AAPL', 'BTC/USD']);
  assert.deepEqual(plain(draws.find((d) => d.kind === 'table').args[0].map((r) => r.market)), ['AAPL', 'BTC/USD']);
});

test('11: with no volatility table it says how to make one and draws no error', async () => {
  const missing = { ...answers, '/api/data/alpha_vol_pct/rows': { __error: 'no dataset named alpha_vol_pct' } };
  const { draws, error } = await runWidget(loadDash(missing), code);
  assert.equal(error, null);
  assert.deepEqual(texts({ draws }), ['No volatility table yet. The daily scan makes it. To start one now: ALPHA, System, Scan now.']);
  assert.equal(draws.filter((d) => d.kind !== 'text').length, 0);
});

test('11b: any other failure of the table call is not hidden', async () => {
  const broken = { ...answers, '/api/data/alpha_vol_pct/rows': { __error: 'the disk is gone' } };
  const { error } = await runWidget(loadDash(broken), code);
  assert.equal(error, 'the disk is gone');
});
