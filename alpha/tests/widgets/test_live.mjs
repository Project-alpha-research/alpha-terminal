// The live Home widgets (Movers, News, This week) and the screener shim they share.
// Why: they draw what the terminal already holds and calculate nothing, so each test feeds
// them a fake answer with one exact result and checks what they draw. The shim runs through
// their real `dashOnMessage`, so their sender check, allowlist and limits apply to it too.
import fs from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDash, runWidget } from './harness.mjs';
import { answers, moverRows, screenerAnswer } from './fixtures.mjs';

const board = JSON.parse(fs.readFileSync(process.env.ALPHA_BOARD_JSON, 'utf8'));
const codeOf = (id) => board.widgets.find((w) => w.id === id).code;
// The board builder fills this token; here it is filled with an empty map, as these tests need no words.
const common = fs
  .readFileSync(new URL('../../widgets/_common.js', import.meta.url), 'utf8')
  .replace('__ALPHA_CLASSES__', '{}')
  .replace('__ALPHA_VOL_WORDS__', '{}')
  .replace('__ALPHA_THINGS__', '{}')
  .replace('__ALPHA_FINDINGS__', '{}');
const plain = (v) => JSON.parse(JSON.stringify(v));
const LABEL = "Reading; no tested edge; today's list (survivors only).";

async function run(id, over = {}) {
  return runWidget(loadDash({ ...answers, ...over }), codeOf(id));
}
const texts = (r) => r.draws.filter((d) => d.kind === 'text').map((d) => d.args[0]);
// The rows of each table, in draw order.
const tables = (r) => r.draws.filter((d) => d.kind === 'table').map((d) => plain(d.args[0]));
const col = (rows, key) => rows.map((x) => x[key]);

test('1: alphaColumn gives the same column name as Python', () => {
  const cases = JSON.parse(fs.readFileSync(process.env.ALPHA_COLUMN_CASES, 'utf8'));
  assert.ok(Object.keys(cases).length >= 6);
  const ctx = vm.createContext({});
  vm.runInContext(common + '\n;globalThis.__c = alphaColumn;', ctx);
  for (const [symbol, expected] of Object.entries(cases)) {
    assert.equal(ctx.__c(symbol), expected, symbol);
  }
});

test('2: gainers and losers keep liquid stocks and ETFs, in the answer order', async () => {
  const r = await run('alpha-home-movers');
  assert.equal(r.error, null);
  const [gainers, losers] = tables(r);
  assert.deepEqual(col(gainers, 'symbol'), ['NVDA', 'SPY', 'XOM']);
  assert.equal(losers[0].symbol, 'XOM');
  assert.ok(!col(losers, 'symbol').includes('TINY') && !col(losers, 'symbol').includes('BTC/USD'));
});

test('3: gaps with volume hold the liquid names with a gap of 3 or more', async () => {
  const r = await run('alpha-home-movers');
  assert.deepEqual(col(tables(r)[2], 'symbol'), ['AMD']);
});

test('4: near 52-week high holds names within 1 of the high', async () => {
  const r = await run('alpha-home-movers');
  assert.deepEqual(col(tables(r)[3], 'symbol'), ['MSFT']);
});

test('5: movers asks four screener calls and the page fetches the snapshot once', async () => {
  const dash = loadDash(answers);
  const r = await runWidget(dash, codeOf('alpha-home-movers'));
  assert.equal(r.error, null);
  assert.deepEqual(r.calls, ['screener', 'screener', 'screener', 'screener']);
  assert.equal(dash.fetched.filter((u) => u.split('?')[0] === '/api/screener').length, 1);
});

test('6: news lists stories for the owner\'s markets only', async () => {
  const r = await run('alpha-home-news');
  assert.equal(r.error, null);
  assert.deepEqual(tables(r)[0], [{ symbol: 'AAPL', headline: 'H1', stories: 2 }]);
});

test('7: news with no alpha_universe says how to make it and reads no rows', async () => {
  const r = await run('alpha-home-news', { '/api/data': [] });
  assert.equal(r.error, null);
  assert.ok(texts(r).includes('Your markets show here after the first scan: alpha-terminal scan'));
  assert.ok(!r.calls.includes('mydata.rows'));
});

test('8: the wire is newest first by seendate', async () => {
  const r = await run('alpha-home-news');
  const wire = tables(r).at(-1);
  assert.deepEqual(col(wire, 'time'), ['20261207T1000', '20261207T0800', '20261206T2300']);
});

test('9: key releases keep the matching events in the answer order', async () => {
  const r = await run('alpha-home-week');
  assert.equal(r.error, null);
  assert.deepEqual(col(tables(r)[0], 'release'), ['CPI YoY', 'FOMC Minutes']);
});

test('10: earnings for the owner\'s markets in the next 7 days', async () => {
  const r = await run('alpha-home-week');
  assert.deepEqual(tables(r)[1], [{ symbol: 'AAPL', date: '2026-12-10', days: 3 }]);
});

test('11: the calendar is asked for the US from today to a later day', async () => {
  const dash = loadDash(answers);
  await runWidget(dash, codeOf('alpha-home-week'));
  const url = dash.fetched.find((u) => u.split('?')[0] === '/api/economic-calendar');
  const q = new URLSearchParams(url.split('?')[1]);
  assert.equal(q.get('region'), 'US');
  assert.ok(q.get('start') < q.get('end'));
});

test('12: a failed page answer reaches the widget as its error', async () => {
  const r = await run('alpha-home-movers', { '/api/screener': { __error: 'boom' } });
  assert.match(r.error, /boom/);
});

test('14: the shim is sorted by their page and refused for a call not on their list', async () => {
  const dash = loadDash({ ...answers, '/api/screener': screenerAnswer(moverRows) });
  const snippet = `
    const a = await alphaScreener({ sort: "change_24h_pct", desc: true, limit: 2 });
    ui.text(JSON.stringify(a.data.map((x) => x.symbol)));
    const bad = await new Promise((resolve) => {
      window.addEventListener("message", (e) => resolve(e.data));
      parent.postMessage({ lse: 1, call: 7, method: "broker.order", args: null }, "*");
    });
    ui.text(JSON.stringify(bad));`;
  const r = await runWidget(dash, common + snippet);
  assert.equal(r.error, null);
  assert.deepEqual(JSON.parse(texts(r)[0]), ['TINY', 'BTC/USD']);
  const bad = JSON.parse(texts(r)[1]);
  assert.equal(bad.ok, false);
  assert.match(bad.error, /no data call named/);
  assert.equal(r.rec.calls.length, 1);
});

test('15: widget.js still drops the screener options the way alphaScreener expects', () => {
  const src = fs.readFileSync(
    new URL('../../../lse_terminal/ui/static/dash/widget.js', import.meta.url), 'utf8');
  const message = 'widget.js changed. If lse.screener now passes its options, replace ' +
    'alphaScreener with lse.screener; else update alphaScreener to the new message shape.';
  assert.ok(src.includes('screener: function () { return call("screener"); }'), message);
  assert.ok(src.includes('post({ call: id, method: method, args:'), message);
});

test('16: each live widget draws the reading label', async () => {
  for (const id of ['alpha-home-movers', 'alpha-home-news', 'alpha-home-week']) {
    const r = await run(id);
    assert.equal(r.error, null, id);
    assert.ok(texts(r).some((t) => t.includes(LABEL)), id);
  }
});
