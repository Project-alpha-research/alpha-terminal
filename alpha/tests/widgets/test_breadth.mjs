// The Home breadth widget on fake table answers.
// Why: it only draws what `alpha_breadth` holds; each test feeds one exact shape and checks what is
// drawn, that a missing table says how to make one, and that the numbers wrap on a phone.
import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDash, runWidget } from './harness.mjs';
import { answers, tableOf } from './fixtures.mjs';

const board = JSON.parse(fs.readFileSync(process.env.ALPHA_BOARD_JSON, 'utf8'));
const { code } = board.widgets.find((w) => w.id === 'alpha-home-breadth');
const plain = (v) => JSON.parse(JSON.stringify(v));
const texts = (r) => r.draws.filter((d) => d.kind === 'text').map((d) => d.args[0]);
const LOSERS = "Losers of the past are missing, so old days look broader than they were and today's place reads a little low.";

test('it draws three numbers with their place, two lines on one scale, and the line on the losers', async () => {
  const r = await runWidget(loadDash(answers), code);
  assert.equal(r.error, null);
  const numbers = r.draws.filter((d) => d.kind === 'number').map((d) => [d.args[0], d.args[1].label, d.args[1].sub]);
  // The second figure has no value on the last day, so its newest one is drawn.
  assert.deepEqual(plain(numbers), [
    [62.4, 'Above the 50-day average', 'higher than 72% of its past days'],
    [61, 'Above the 200-day average', 'higher than 55% of its past days'],
    [3.2, 'New highs less new lows', 'higher than 81% of its past days'],
  ]);
  const [line] = r.draws.filter((d) => d.kind === 'line');
  assert.deepEqual(plain(line.args[0].map((s) => [s.name, s.data.map((p) => p.v)])),
    [['above 50-day', [58.4, 62.4]], ['above 200-day', [61]]]);
  assert.deepEqual([line.args[1].min, line.args[1].max], [0, 100]);
  assert.deepEqual(texts(r), ['300 stocks of the library, survivors only, UTC days. ' + LOSERS]);
});

test('it draws the last 250 days and no more', async () => {
  const rows = Array.from({ length: 300 }, (_, i) => ({ time: new Date(Date.UTC(2026, 1, 12 + i)).toISOString().slice(0, 10),
    above_50: i / 3, above_200: 50, highs_less_lows: 0, counted_50: 300 }));
  const r = await runWidget(loadDash({ ...answers, '/api/data/alpha_breadth/rows': tableOf(rows) }), code);
  const [line] = r.draws.filter((d) => d.kind === 'line');
  assert.deepEqual(plain(line.args[0].map((s) => s.data.length)), [250, 250]);
  assert.equal(line.args[0][0].data[0].t, rows[50].time);
  // No place in this table: the widget says so and does not show a number it does not have.
  assert.ok(r.draws.filter((d) => d.kind === 'number').every((d) => d.args[1].sub === 'no place in its past yet'));
});

test('without the table it says how to make one; with too few stocks it says that', async () => {
  const none = { __error: 'no dataset named alpha_breadth' };
  const missing = await runWidget(loadDash({ ...answers, '/api/data/alpha_breadth/rows': none }), code);
  assert.equal(missing.error, null);
  assert.deepEqual(texts(missing), ['No breadth table yet. The daily scan makes it. To start one now: ALPHA, System, Scan now.']);
  assert.equal(missing.draws.length, 1);
  const few = tableOf([{ time: '2026-12-04', counted_50: 12, counted_200: 12, counted_252: 12 }]);
  const short = await runWidget(loadDash({ ...answers, '/api/data/alpha_breadth/rows': few }), code);
  assert.equal(short.error, null);
  assert.deepEqual(texts(short), ['Too few stocks in the bars library for a breadth.',
    '12 stocks of the library, survivors only, UTC days. ' + LOSERS]);
});

test('at phone width the numbers wrap: they stand in one row of theirs, and that row wraps', async () => {
  const { draws } = await runWidget(loadDash(answers), code);
  const kinds = draws.map((d) => d.kind);
  assert.deepEqual(kinds, ['row', 'number', 'number', 'number', 'line', 'text']);
  const dash = fs.readFileSync(new URL('../../../lse_terminal/ui/static/dash/dash.js', import.meta.url), 'utf8');
  assert.match(dash, /\.w-row\{[^}]*flex-wrap:wrap/);
  assert.match(dash, /\.w-out\{[^}]*overflow:auto/);
  // Nothing in the widget asks for a width of its own.
  assert.ok(!/width/.test(code.split('Home market breadth')[1]));
});
