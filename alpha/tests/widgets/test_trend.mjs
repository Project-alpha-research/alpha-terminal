// The Home trend widget on fake table answers.
// Why: it only draws what `alpha_trend` and `alpha_trend_breadth` hold; each test feeds one exact
// shape and checks what is drawn, and that a missing table says how to make one.
import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDash, runWidget } from './harness.mjs';
import { answers } from './fixtures.mjs';

const board = JSON.parse(fs.readFileSync(process.env.ALPHA_BOARD_JSON, 'utf8'));
const code = board.widgets.find((w) => w.id === 'alpha-home-trend').code;
const plain = (v) => JSON.parse(JSON.stringify(v));
const texts = (r) => r.draws.filter((d) => d.kind === 'text').map((d) => d.args[0]);

test('14: it draws the share in an uptrend, the markets by forecast, and the footer', async () => {
  const { draws, error } = await runWidget(loadDash(answers), code);
  assert.equal(error, null);
  const numbers = draws.filter((d) => d.kind === 'number');
  assert.equal(numbers[0].args[0], 50);
  assert.equal(numbers[0].args[1].label, 'Share of markets in uptrend');
  assert.deepEqual(plain(numbers.slice(1).map((d) => [d.args[0], d.args[1].label])),
    [[100, 'Stock'], [0, 'Crypto']]);
  const rows = plain(draws.find((d) => d.kind === 'table').args[0]);
  assert.deepEqual(rows.map((r) => [r.market, r.cls, r.forecast, r.last]), [
    ['AAPL', 'Stock', 12.5, '2026-12-04'],
    ['BTC/USD', 'Crypto', -3.0, '2026-12-06'],
  ]);
  const line = plain(draws.find((d) => d.kind === 'line').args[0]);
  assert.deepEqual(line.map((p) => p.v), [100, 100, 50]);
  const last = texts({ draws }).at(-1);
  assert.equal(last, 'Forecasts run from -20 (strong fall) to +20 (strong rise). They come from the standard ' +
    'settings of an open-source trend program, not from tests on your markets.');
});

test('14b: a forecast above zero is drawn up and one below zero down', async () => {
  const { draws } = await runWidget(loadDash(answers), code);
  const forecast = draws.find((d) => d.kind === 'table').args[1].columns.find((c) => c.key === 'forecast');
  assert.equal(forecast.decimals, 1);
  assert.deepEqual([forecast.tone(12.5), forecast.tone(-3.0), forecast.tone(0)], ['up', 'down', null]);
});

test('15: with no trend table it says how to make one and draws no error', async () => {
  const missing = { ...answers, '/api/data/alpha_trend/rows': { __error: 'no dataset named alpha_trend' } };
  const { draws, error } = await runWidget(loadDash(missing), code);
  assert.equal(error, null);
  assert.deepEqual(texts({ draws }), ['No trend table yet. The daily scan makes it. To start one now: ALPHA, System, Scan now.']);
  assert.equal(draws.filter((d) => d.kind !== 'text').length, 0);
});

test('15b: any other failure of the table call is not hidden', async () => {
  const broken = { ...answers, '/api/data/alpha_trend/rows': { __error: 'the disk is gone' } };
  const { error } = await runWidget(loadDash(broken), code);
  assert.equal(error, 'the disk is gone');
});
