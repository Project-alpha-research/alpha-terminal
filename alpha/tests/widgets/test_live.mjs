// The live Home widgets (Movers, News, This week) and the screener shim they share.
// Why: they draw what the terminal already holds and calculate nothing, so each test feeds
// them a fake answer with one exact result and checks what they draw. The shim runs through
// their real `dashOnMessage`, so their sender check, allowlist and limits apply to it too.
import fs from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDash, runWidget } from './harness.mjs';
import { answers, floorRows, moverRows, screenerAnswer, screenerRow } from './fixtures.mjs';

const board = JSON.parse(fs.readFileSync(process.env.ALPHA_BOARD_JSON, 'utf8'));
const codeOf = (id) => board.widgets.find((w) => w.id === id).code;
// The board builder fills this token; here it is filled with an empty map, as these tests need no words.
const common = fs
  .readFileSync(new URL('../../widgets/_common.js', import.meta.url), 'utf8')
  .replace('__ALPHA_CLASSES__', '{}')
  .replace('__ALPHA_VOL_WORDS__', '{}')
  .replace('__ALPHA_THINGS__', '{}')
  .replace('__ALPHA_FINDINGS__', '{}')
  .replace('__ALPHA_NO_EDGE__', '""')
  .replace('__ALPHA_FOOTER__', '""');
const plain = (v) => JSON.parse(JSON.stringify(v));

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

test('6: news lists stories for the owner\'s markets only, as two lines each', async () => {
  const r = await run('alpha-home-news');
  assert.equal(r.error, null);
  const t = texts(r);
  const i = t.indexOf('Your markets');
  assert.deepEqual(t.slice(i + 1, i + 3), ['AAPL: H1', '8 Dec 09:30 UTC · 2 stories in 24 hours']);
  assert.equal(tables(r).length, 0);
});

test('7: news with no alpha_universe says how to make it and reads no rows', async () => {
  const r = await run('alpha-home-news', { '/api/data': [] });
  assert.equal(r.error, null);
  assert.ok(texts(r).includes('Your markets show here after the first scan: alpha-terminal scan'));
  assert.ok(!r.calls.includes('mydata.rows'));
});

test('8: the wire is newest first by seendate, with one time line per batch', async () => {
  const r = await run('alpha-home-news');
  const t = texts(r);
  assert.deepEqual(t.slice(t.indexOf('Wire') + 1, -1), [
    'Seen 7 Dec 11:45 UTC', 'Late story (Wire B)', 'Same batch story (Wire D)',
    'Seen 7 Dec 08:00 UTC', 'Early story (Wire A)',
    'Seen 6 Dec 23:00 UTC', 'Old story (Wire C)',
  ]);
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

test('16: no live widget draws the page lines; the status widget holds them', async () => {
  for (const id of ['alpha-home-movers', 'alpha-home-news', 'alpha-home-week']) {
    const r = await run(id);
    assert.equal(r.error, null, id);
    assert.ok(!texts(r).some((t) => t.includes('no tested edge') || t.includes('survivors only')), id);
  }
});

const formatters = () => {
  const ctx = vm.createContext({});
  vm.runInContext(common + '\n;globalThis.__f = { alphaNum, alphaTime };', ctx);
  return ctx.__f;
};
const FLOOR_ROWS = [...moverRows, ...floorRows];
const NO_ONE = 'The floor hid 1 name ranked above the last one shown.';

test('17: alphaNum gives one precision per kind and a dash for no number', () => {
  const { alphaNum } = formatters();
  const cases = [
    [1234.5, 'price', '1,234.50'], [12.3456, 'price', '12.35'], [0.56789, 'price', '0.5679'],
    [-3, 'price', '-3.00'], [0.00004, 'price', '0.0000'],
    [1e15, 'price', '1,000,000,000,000,000.00'],
    [5, 'pct', '+5.0'], [-4.04, 'pct', '-4.0'], [-0.04, 'pct', '0.0'], [0, 'pct', '0.0'],
    [-0, 'pct', '0.0'], [12345.67, 'pct', '+12,345.7'],
    [3, 'times', '3.0×'], [0.0006, 'times', '0.0×'], [1234, 'count', '1,234'],
    [1e7, 'money', '$10m'], [2.5e9, 'money', '$2.5bn'], [1500, 'money', '$1.5k'], [5, 'money', '$5'],
    [-2.5e6, 'money', '-$2.5m'], [1e15, 'money', '$1,000,000bn'],
    [null, 'pct', '–'], [NaN, 'price', '–'], [Infinity, 'count', '–'], ['7', 'pct', '–'],
  ];
  for (const [v, kind, expected] of cases) {
    assert.equal(alphaNum(v, kind), expected, `${String(v)} as ${kind}`);
  }
});

test('18: alphaNum refuses a kind it does not know', () => {
  const { alphaNum } = formatters();
  assert.throws(() => alphaNum(1, 'x'), (e) => e.message === 'alphaNum has no kind named x.');
});

test('19: alphaTime reads the wire stamp and an ISO time as UTC, and refuses the rest', () => {
  const { alphaTime } = formatters();
  const cases = [
    ['20261207T114500Z', '7 Dec 11:45 UTC'], ['20261207T1000', '7 Dec 10:00 UTC'],
    ['2026-12-07T11:45:00+01:00', '7 Dec 10:45 UTC'], ['2026-12-07T09:05:00Z', '7 Dec 09:05 UTC'],
    ['2026-12-07T11:45:00', '–'], ['20261340T250000Z', '–'], ['', '–'], [null, '–'],
    [1796601600, '–'], ['soon', '–'],
  ];
  for (const [t, expected] of cases) assert.equal(alphaTime(t), expected, String(t));
});

test('20: the floor hides penny and thin names, skips other listings, and counts what it hid', async () => {
  const r = await run('alpha-home-movers', { '/api/screener': screenerAnswer(FLOOR_ROWS) });
  assert.equal(r.error, null);
  assert.deepEqual(col(tables(r)[0], 'symbol'), ['NVDA', 'SPY', 'XOM']);
  const shown = tables(r).flatMap((t) => col(t, 'symbol'));
  for (const s of ['PENNY', 'NOVOL', 'ZERO', 'NOPRICE', 'TINY', 'LONG.UK', 'BTC/USD']) {
    assert.ok(!shown.includes(s), s);
  }
  const hid = texts(r).filter((t) => t.startsWith('The floor hid'));
  assert.deepEqual(hid, Array(2).fill('The floor hid 5 names ranked above the last one shown.'));
});

test('21: the count stops at the last row shown', async () => {
  const g = (n, change) => screenerRow('G' + n, 'stock', { exchange: 'NYSE', avg_volume_20d: 2e6, change_24h_pct: change });
  const low = (symbol, change) =>
    screenerRow(symbol, 'stock', { exchange: 'NYSE', price: 1, avg_volume_20d: 5e7, change_24h_pct: change });
  const data = [...Array(9).keys()].map((i) => g(i + 1, 9 - i));
  const r = await run('alpha-home-movers',
    { '/api/screener': screenerAnswer([...data, low('LOW1', 100), low('LOW2', 0.5)]) });
  assert.equal(r.error, null);
  assert.deepEqual(col(tables(r)[0], 'symbol'), ['G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8']);
  const at = r.draws.findIndex((d) => d.kind === 'table');
  assert.deepEqual([r.draws[at + 1].kind, r.draws[at + 1].args[0]], ['text', NO_ONE]);
});

test('22: a section with only hidden names says none now, then how many it hid', async () => {
  const low = screenerRow('LOW', 'stock', { exchange: 'NYSE', price: 1, avg_volume_20d: 5e7, change_24h_pct: 50 });
  const r = await run('alpha-home-movers', { '/api/screener': screenerAnswer([low]) });
  assert.equal(r.error, null);
  const t = texts(r);
  assert.deepEqual(t.slice(t.indexOf('Gainers') + 1, t.indexOf('Gainers') + 3), ['None now.', NO_ONE]);
});

test('23: the movers footer states the scope, the floor and where to see every name', async () => {
  const t = texts(await run('alpha-home-movers'));
  assert.ok(t.includes('US-listed stocks and ETFs only (NASDAQ, NYSE, AMEX, CBOE): the screener gives no ' +
    'currency, and London prices are in pence. Floor: $5 or more, trading $10m or more a day ' +
    '(price × 20-day average volume). A name with no price or volume is under the floor. ' +
    'To see every name, open MARKETS > SCREENER and sort by 24h %, Rel vol or 52w high %.'));
  assert.ok(t.includes("Vol ÷ 20d avg is today's volume so far (UTC day) over the 20-day average, " +
    'so it is low until the US session trades.'));
});

test('24: movers columns drop Rel vol except in the gaps table, and format through alphaNum', async () => {
  const r = await run('alpha-home-movers');
  const specs = r.draws.filter((d) => d.kind === 'table').map((d) => d.args[1].columns);
  const labels = (c) => plain(c.map((x) => x.label));
  assert.deepEqual(labels(specs[0]), ['Symbol', 'Price', '24h %', 'Gap %']);
  assert.deepEqual(labels(specs[2]), ['Symbol', 'Price', 'Gap %', '24h %', 'Vol ÷ 20d avg']);
  assert.ok(!specs.flat().some((c) => c.label === 'Rel vol'));
  const fmt = (key) => specs[2].find((c) => c.key === key).format;
  assert.equal(fmt('price')(10), '10.00');
  assert.equal(fmt('change')(5), '+5.0');
  assert.equal(fmt('rel')(3), '3.0×');
  assert.equal(fmt('gap')(null), '–');
});

test('25: movers asks each screener call for 1000 rows', async () => {
  const r = await run('alpha-home-movers');
  const asked = r.asked.filter((m) => m.method === 'screener');
  assert.equal(asked.length, 4);
  for (const m of asked) assert.equal(m.args.limit, 1000);
});

test('26: movers and news format only through alphaNum and alphaTime', () => {
  for (const file of ['movers.js', 'news.js']) {
    const src = fs.readFileSync(new URL('../../widgets/' + file, import.meta.url), 'utf8');
    assert.ok(!src.includes('toFixed('), file);
    assert.ok(!src.includes('toLocaleString('), file);
  }
});

test('27: news with an empty wire says so and draws no time line', async () => {
  const r = await run('alpha-home-news', { '/api/news/feed': { events: [] } });
  assert.equal(r.error, null);
  const t = texts(r);
  assert.ok(t.includes('The wire has no stories now.'));
  assert.ok(!t.some((x) => x.startsWith('Seen')));
});

test('28: the news footer explains the wire times', async () => {
  const t = texts(await run('alpha-home-news')).at(-1);
  assert.ok(t.includes('All times UTC.') && t.includes('15-minute batches'));
});
