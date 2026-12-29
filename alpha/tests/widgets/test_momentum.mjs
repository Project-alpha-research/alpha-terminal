// The Home momentum widget on fake table answers.
// Why: it only draws what `alpha_mom_rank`, `alpha_rev_rank`, `alpha_crash` and `alpha_universe`
// hold; each test feeds one exact shape and checks what is drawn, and that a missing table says
// how to make one.
import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDash, runWidget } from './harness.mjs';
import { answers as shared, tableOf } from './fixtures.mjs';

const board = JSON.parse(fs.readFileSync(process.env.ALPHA_BOARD_JSON, 'utf8'));
const code = board.widgets.find((w) => w.id === 'alpha-home-momentum').code;
// The shared universe holds two markets, because the news and earnings widgets read it as the
// owner's list; here a second stock must be in it, so this file brings its own universe.
const answers = {
  ...shared,
  '/api/data/alpha_universe/rows': tableOf([{ time: '2026-12-07', aapl: 1, msft: 1, btc_usd: 3 }]),
};
const plain = (v) => JSON.parse(JSON.stringify(v));
const texts = (r) => r.draws.filter((d) => d.kind === 'text').map((d) => d.args[0]);

test('13: it names the markets with the crash flag on and ranks each class by momentum', async () => {
  const { draws, error } = await runWidget(loadDash(answers), code);
  assert.equal(error, null);
  const numbers = draws.filter((d) => d.kind === 'number');
  assert.deepEqual(plain(numbers.map((d) => [d.args[0], d.args[1].label, d.args[1].tone])),
    [[1, 'Markets with crash flag on', 'down']]);
  assert.ok(texts({ draws }).includes('Crash flag on: MSFT'));
  const tables = draws.filter((d) => d.kind === 'table');
  assert.equal(tables.length, 1);
  for (const head of ['Stock', 'ETF', 'Crypto']) assert.ok(!texts({ draws }).includes(head), head);
  const rows = plain(tables[0].args[0]);
  assert.deepEqual(rows.map((r) => [r.market, r.cls, r.momentum, r.reversal, r.last]), [
    ['AAPL', 'Stock', 100, 0, '2026-12-04'],
    ['MSFT', 'Stock', 0, 100, '2026-12-04'],
  ]);
  const columns = tables[0].args[1].columns;
  assert.deepEqual(plain(columns.map((c) => c.label)), ['Market', 'Class', 'Momentum rank', 'Reversal rank', 'Last bar']);
  assert.equal(columns[2].decimals, 0);
  assert.equal(columns[3].decimals, 0);
  const last = texts({ draws }).at(-1);
  assert.ok(last.includes('Ranks run from 0 to 100 inside each class.'));
  for (const gone of ['no tested edge', 'Last completed bar', 'Bars are UTC']) assert.ok(!last.includes(gone), gone);
});

test('13b: with no crash flag on it says so and draws no number', async () => {
  const calm = { ...answers };
  calm['/api/data/alpha_crash/rows'] = {
    ...answers['/api/data/alpha_crash/rows'],
    rows: [{ time: '2026-12-04', aapl: 0, msft: 0, btc_usd: 0 }],
  };
  const { draws, error } = await runWidget(loadDash(calm), code);
  assert.equal(error, null);
  assert.ok(texts({ draws }).includes('Crash flag: off in every market.'));
  assert.equal(draws.filter((d) => d.kind === 'number').length, 0);
});

test('13c: a market with no momentum rank is left out of its table', async () => {
  const gap = { ...answers };
  gap['/api/data/alpha_mom_rank/rows'] = {
    ...answers['/api/data/alpha_mom_rank/rows'],
    rows: [{ time: '2026-12-04', aapl: 100, msft: null, btc_usd: null }],
  };
  const { draws } = await runWidget(loadDash(gap), code);
  const rows = plain(draws.find((d) => d.kind === 'table').args[0]);
  assert.deepEqual(rows.map((r) => r.market), ['AAPL']);
});

test('14: with no momentum table it says how to make one and draws no error', async () => {
  const missing = { ...answers, '/api/data/alpha_mom_rank/rows': { __error: 'no dataset named alpha_mom_rank' } };
  const { draws, error } = await runWidget(loadDash(missing), code);
  assert.equal(error, null);
  assert.deepEqual(texts({ draws }), ['No momentum table yet. The daily scan makes it. To start one now: ALPHA, System, Scan now.']);
  assert.equal(draws.filter((d) => d.kind !== 'text').length, 0);
});

test('14b: any other failure of the table call is not hidden', async () => {
  const broken = { ...answers, '/api/data/alpha_mom_rank/rows': { __error: 'the disk is gone' } };
  const { error } = await runWidget(loadDash(broken), code);
  assert.equal(error, 'the disk is gone');
});

test('13d: two stocks, two ETFs and a crypto make one table of five rows, by class then momentum', async () => {
  const mixed = {
    ...answers,
    '/api/data/alpha_universe/rows': tableOf([{ time: '2026-12-07', spy: 2, aapl: 1, qqq: 2, msft: 1, btc_usd: 3 }]),
    '/api/data/alpha_mom_rank/rows': tableOf([{ time: '2026-12-04', spy: 10, aapl: 20, qqq: 90, msft: 80, btc_usd: 50 }]),
    '/api/data/alpha_rev_rank/rows': tableOf([{ time: '2026-12-04', spy: 1, aapl: 2, qqq: 3, msft: 4, btc_usd: 5 }]),
    '/api/data/alpha_crash/rows': tableOf([{ time: '2026-12-04', spy: 0, aapl: 0, qqq: 0, msft: 0, btc_usd: 0 }]),
  };
  const { draws, error } = await runWidget(loadDash(mixed), code);
  assert.equal(error, null);
  const tables = draws.filter((d) => d.kind === 'table');
  assert.equal(tables.length, 1);
  const rows = plain(tables[0].args[0]);
  assert.deepEqual(rows.map((r) => [r.market, r.cls]), [
    ['MSFT', 'Stock'], ['AAPL', 'Stock'], ['QQQ', 'ETF'], ['SPY', 'ETF'], ['BTC/USD', 'Crypto']]);
});
