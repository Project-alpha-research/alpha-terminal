// The Home small charts on fake table answers.
// Why: fifteen charts can only be compared when they share one scale, so each test reads what every
// chart was given, not only that charts were drawn.
import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDash, runWidget } from './harness.mjs';
import { answers, tableOf } from './fixtures.mjs';

const board = JSON.parse(fs.readFileSync(process.env.ALPHA_BOARD_JSON, 'utf8'));
const widget = board.widgets.find((w) => w.id === 'alpha-home-small-charts');
const plain = (v) => JSON.parse(JSON.stringify(v));
const texts = (r) => r.draws.filter((d) => d.kind === 'text').map((d) => d.args[0]);
const lines = (r) => r.draws.filter((d) => d.kind === 'line');
const PATH = '/api/data/alpha_small_charts/rows';
const dashFile = (name) => fs.readFileSync(new URL(`../../../lse_terminal/ui/static/dash/${name}`, import.meta.url), 'utf8');

test('fifteen charts get one scale, the lowest and the highest value of the table', async () => {
  const names = Array.from({ length: 15 }, (_, i) => 'm' + i);
  const row = (time, value) => ({ time, ...Object.fromEntries(names.map((n, i) => [n, value(i)])) });
  const table = tableOf([row('2026-12-03', () => 0), row('2026-12-04', (i) => (i === 3 ? -12.4 : 2 * i)), row('2026-12-07', () => 1)]);
  const r = await runWidget(loadDash({ ...answers, [PATH]: table }), widget.code);
  assert.equal(r.error, null);
  assert.equal(lines(r).length, 15);
  for (const { args: [, options] } of lines(r)) assert.deepEqual(plain(options), { min: -12.4, max: 28 });
  assert.equal(r.draws.filter((d) => d.kind === 'row').length, 3);
  assert.deepEqual(texts(r), ['Change over 60 trading days in percent. Every chart has the scale -12.4% to +28.0%.']);
});

test('each chart has two lines: the market with its last value, and no change', async () => {
  const r = await runWidget(loadDash(answers), widget.code);
  assert.equal(r.error, null);
  assert.deepEqual(plain(lines(r).map((d) => d.args[0].map((s) => [s.name, s.data.map((p) => p.v)]))), [
    [['SPY +3.1%', [0, 1.5, 3.1]], ['0', [0, 0, 0]]],
    [['QQQ -4.0%', [0, -4]], ['0', [0, 0, 0]]],
    [['BTC/USD 0.0%', [0, 6.2, 0]], ['0', [0, 0, 0]]],
  ]);
  assert.deepEqual(plain(lines(r)[1].args[0][0].data.map((p) => p.t)), ['2026-12-03', '2026-12-04']);
});

test('without the table it says how to make one', async () => {
  const gone = { ...answers, [PATH]: { __error: 'no dataset named alpha_small_charts' } };
  const r = await runWidget(loadDash(gone), widget.code);
  assert.equal(r.error, null);
  assert.deepEqual(texts(r), ['No small charts yet. The daily scan makes it. To start one now: ALPHA, System, Scan now.']);
  assert.equal(r.draws.length, 1);
  const broken = await runWidget(loadDash({ ...answers, [PATH]: { __error: 'the disk is gone' } }), widget.code);
  assert.equal(broken.error, 'the disk is gone');
});

test('old data is said first', async () => {
  const r = await runWidget(loadDash(answers), widget.code, { now: '2026-12-13T08:00:00Z' });
  assert.deepEqual(plain({ kind: r.draws[0].kind, args: r.draws[0].args }), { kind: 'number', args: [6, { label: 'days old: old data', tone: 'down', decimals: 0 }] });
});

test('the box is high enough for three rows, the line below and the line on old data', () => {
  const [css, code] = [dashFile('dash.css'), dashFile('dash.js')];
  const px = (text, pattern) => Number(pattern.exec(text)[1]);
  const row = px(css, /grid-auto-rows: (\d+)px/), gap = px(css, /grid-auto-rows: \d+px; gap: (\d+)px/);
  const head = px(css, /\.dash-card-head \{\s*flex: none;[^}]*height: (\d+)px/);
  const chart = px(code, /\.w-chart\{flex:1 1 140px;min-height:(\d+)px/);
  const between = px(code, /\.w-out\{[^}]*gap:(\d+)px;padding:12px 14px 12px/);
  const box = widget.h * row + (widget.h - 1) * gap - head - 24;
  const OLD_DATA = 12 * 1.45 + 2 + 30 * 1.15, LINE = 12 * 1.45;
  const need = 3 * chart + LINE + OLD_DATA + 4 * between;
  assert.ok(box >= need, `${box} pixels for ${need}`);
  assert.equal(widget.w, 12);
  // Five charts of 140 pixels stand side by side in the full width; a phone shows fewer, as rows wrap.
  assert.match(code, /\.w-row\{[^}]*flex-wrap:wrap/);
});
