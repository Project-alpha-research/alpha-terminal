// The words and tables of the whole Home board: the two page lines, the shared table helpers.
// Why: "Readings; no tested edge." and the footer line belong to the page, so one widget draws
// each and the others none; and a table must never run two columns together or have no rows.
// These tests look at the whole board, so a widget added later is held to the same rules.
import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadCommon, loadDash, runWidget } from './harness.mjs';
import { answers, screenerAnswer, screenerRow } from './fixtures.mjs';

const board = JSON.parse(fs.readFileSync(process.env.ALPHA_BOARD_JSON, 'utf8'));
const codeOf = (id) => board.widgets.find((w) => w.id === id).code;
const plain = (v) => JSON.parse(JSON.stringify(v));
const run = (id, over = {}) => runWidget(loadDash({ ...answers, ...over }), codeOf(id));
const texts = (r) => r.draws.filter((d) => d.kind === 'text').map((d) => d.args[0]);

const NO_EDGE = 'Readings; no tested edge.';
const FOOTER = 'UTC daily bars; last bar 2026-12-07; survivors only.';

// The table the data library lists for a name, as `/api/data` gives it.
const listed = (name, last_ts) => ({ symbol: name, name, kind: 'series', rows: 1,
  first_ts: 1796515200, last_ts, folder: 'ALPHA Home' });
// A fixture table as the existing fixtures build it; `overrides` replace what differs.
const tables = (overrides = {}) => ({ ok: true, nrows: 1, truncated: false,
  rows: [{ time: '2026-12-04', aapl: null, btc_usd: null }],
  fields: [{ name: 'time', type: 'date' }, { name: 'aapl', type: 'number' }, { name: 'btc_usd', type: 'number' }],
  ...overrides });
const withList = (entries) => ({ ...answers, '/api/data': entries });
// Their rule for a right-aligned column (widget.js, function `table`), as a list of booleans.
const rightOf = (rows, columns) => columns.map((c, i) => (c.align || (
  rows.length > 0 && rows.slice(0, 20).every((r) => r == null || r[c.key] == null || Number.isFinite(r[c.key]))
    ? 'right' : 'left')) === 'right');

test('4: the board draws "Readings; no tested edge." and the footer once, in the status widget', async () => {
  const data = withList([
    listed('alpha_universe', 1796601600), listed('alpha_trend', 1796515200), listed('alpha_engine', 1796688000)]);
  const found = [];
  for (const w of board.widgets) {
    const r = await runWidget(loadDash({ ...answers, ...data,
      '/api/data/alpha_engine/rows': tables({ rows: [{ time: '2026-12-08', engine_ours: 1, plugin_errors: 0 }],
        fields: [{ name: 'time', type: 'date' }, { name: 'engine_ours', type: 'number' }, { name: 'plugin_errors', type: 'number' }] }),
    }), w.code);
    assert.equal(r.error, null, `${w.id}: ${r.error}`);
    for (const t of texts(r)) {
      // The breadth widget reads another list than the page, so it says itself what that list lacks.
      if (w.id === 'alpha-home-breadth' && / stocks of the library, survivors only, UTC days\. /.test(t)) continue;
      if (t === NO_EDGE || t === FOOTER) found.push([w.id, t]);
      else for (const banned of ['no tested edge', 'survivors only', 'Bars are UTC', 'Last completed bar']) {
        assert.ok(!String(t).includes(banned), `${w.id} draws "${banned}": ${t}`);
      }
    }
  }
  assert.deepEqual(found, [['alpha-home-status', NO_EDGE], ['alpha-home-status', FOOTER]]);
});

test('5: with no date for alpha_universe the footer says the last bar is not known', async () => {
  for (const list of [[listed('alpha_universe', null)], [listed('alpha_trend', 1796515200)]]) {
    const t = texts(await run('alpha-home-status', { '/api/data': list }));
    assert.ok(t.includes('UTC daily bars; last bar not known; survivors only.'), JSON.stringify(t));
  }
});

test('6: with no Home table the status widget says how to make one and draws no page line', async () => {
  const r = await run('alpha-home-status', { '/api/data': [] });
  assert.equal(r.error, null);
  assert.deepEqual(texts(r), ['No Home tables yet. The daily scan makes it. To start one now: ALPHA, System, Scan now.']);
  assert.equal(r.draws.filter((d) => d.kind === 'table').length, 0);
});

test('7: each widget footer holds only what is true of that widget', async () => {
  const last = async (id) => texts(await run(id)).at(-1);
  assert.equal(await last('alpha-home-trend'),
    'Forecasts run from -20 (strong fall) to +20 (strong rise). They come from the standard settings of an ' +
    'open-source trend program, not from tests on your markets.');
  assert.equal(await last('alpha-home-earnings'),
    "Earnings dates are the screener's current values; past dates are not kept.");
  assert.equal(await last('alpha-home-news'),
    'Headlines are live; they are not kept. Wire times are when the GDELT crawl saw a story; ' +
    'it reads in 15-minute batches, so stories share a time. All times UTC.');
  assert.equal(await last('alpha-home-gainers'),
    'US stocks and ETFs, $5 or more, $10m or more a day. LSE screener, 2026-12-08 14:30 UTC.');
  assert.equal(await last('alpha-home-vol'),
    "Realised volatility of the last 21 bars, against the same market's last 3 years.");
});

test('8: a column after a number column is right-aligned; the number column keeps its own rule', () => {
  const { alphaColumns } = loadCommon();
  const out = plain(alphaColumns([{ m: 'X', n: 1.5, d: 'a' }],
    [{ key: 'm' }, { key: 'n' }, { key: 'd' }]));
  assert.equal(out[2].align, 'right');
  assert.ok(!('align' in out[0]) && !('align' in out[1]));
});

test('9: the chain runs on: every column after a right-aligned one is right-aligned', () => {
  const { alphaColumns } = loadCommon();
  const out = plain(alphaColumns([{ n: 1, d: 'a', e: 'b' }],
    [{ key: 'n', align: 'right' }, { key: 'd' }, { key: 'e' }]));
  assert.deepEqual([out[1].align, out[2].align], ['right', 'right']);
});

test('10: with no number column, or no rows, no align is added', () => {
  const { alphaColumns } = loadCommon();
  assert.ok(plain(alphaColumns([{ m: 'X', d: 'a' }], [{ key: 'm' }, { key: 'd' }])).every((c) => !('align' in c)));
  assert.ok(plain(alphaColumns([], [{ key: 'n' }, { key: 'd' }])).every((c) => !('align' in c)));
});

test('11: a column of nulls counts as numbers, as in their rule', () => {
  const { alphaColumns } = loadCommon();
  const out = plain(alphaColumns([{ n: null, d: 'a' }], [{ key: 'n' }, { key: 'd' }]));
  assert.equal(out[1].align, 'right');
});

test('12: alphaColumns changes neither the columns nor the rows it was given', () => {
  const { alphaColumns } = loadCommon();
  const rows = [{ n: 1, d: 'a' }];
  const first = rows[0];
  const columns = [{ key: 'n' }, { key: 'd' }];
  alphaColumns(rows, columns);
  assert.ok(columns.every((c) => !('align' in c)));
  assert.equal(rows.length, 1);
  assert.equal(rows[0], first);
  assert.deepEqual(plain(rows), [{ n: 1, d: 'a' }]);
});

test('13: alphaRows draws a table for rows and a dim small sentence for none', () => {
  const { alphaRows } = loadCommon();
  const drawn = [];
  // Their table gives its element back; alphaRows sets the least height on it.
  const ui = { table: (...a) => { drawn.push(['table', ...a]); return { style: {} }; }, text: (...a) => { drawn.push(['text', ...a]); return { style: {} }; } };
  alphaRows(ui, [], { columns: [] }, 'None here.');
  assert.deepEqual(plain(drawn), [['text', 'None here.', { dim: true, small: true }]]);
  drawn.length = 0;
  alphaRows(ui, [{ a: 1 }], { columns: [] }, 'None here.');
  assert.deepEqual(plain(drawn.map((d) => d[0])), ['table', 'text']); // the line on moving sideways, hidden
});

test('13b: a table wider than its box says how to see the rest, until the box is wide enough', () => {
  let watched = null, changed = null;
  const { alphaRows } = loadCommon({ ResizeObserver: class {
    constructor(fn) { changed = fn; }
    observe(el) { watched = el; }
  } });
  const table = { style: {}, scrollWidth: 900, clientWidth: 400 }, line = { style: {} }, said = [];
  alphaRows({ table: () => table, text: (...a) => { said.push(a); return line; } }, [{ a: 1 }], { columns: [] }, 'None.');
  assert.deepEqual(plain(said), [['Move the table sideways for more columns.', { dim: true, small: true }]]);
  assert.equal(watched, table);
  changed();
  assert.equal(line.style.display, '');
  table.clientWidth = 900;
  changed();
  assert.equal(line.style.display, 'none');
});

test('13c: a stored market name is shown as the owner knows it', () => {
  const { alphaMarket } = loadCommon();
  for (const [stored, shown] of [['btc_usd', 'BTC/USD'], ['eth_usdt', 'ETH/USDT'], ['brk_b', 'BRK.B'], ['spy', 'SPY'],
    ['a_b_usd', 'A_B/USD'], ['spy_gld', 'SPY_GLD'], ['usd', 'USD'], ['panel_stock', 'All stocks'], ['panel_etf', 'All ETFs'],
    ['panel_crypto', 'All coins'], ['panel_crypto_wide', 'All coins, with those that left'], ['panel_small', 'All small stocks'],
    ['panel_all', 'All markets'], ['panel_list_1a2b3c4d', 'A list of markets'], ['panel_btc_usd_gld', 'A list of markets']]) {
    assert.equal(alphaMarket(stored), shown, stored);
  }
});

test('13d: the daily brief names a market as the widgets do', () => {
  const { alphaMarket } = loadCommon();
  const cases = JSON.parse(fs.readFileSync(process.env.ALPHA_MARKET_CASES, 'utf8'));
  assert.ok(Object.keys(cases).length > 5);
  for (const [stored, shown] of Object.entries(cases)) assert.equal(alphaMarket(stored), shown, stored);
});

test('14: their table keeps the alignment rule that alphaColumns copies', () => {
  const src = fs.readFileSync(new URL('../../../lse_terminal/ui/static/dash/widget.js', import.meta.url), 'utf8');
  assert.ok(src.includes('(c.align || (numeric[i] ? "right" : "left")) === "right"'),
    'widget.js changed its alignment rule; update alphaColumns.');
});

test('15: no widget draws a table with no rows, or a left column right after a right one', async () => {
  for (const w of board.widgets) {
    const r = await runWidget(loadDash(answers), w.code);
    assert.equal(r.error, null, `${w.id}: ${r.error}`);
    for (const d of r.draws.filter((x) => x.kind === 'table')) {
      const [rows, opts] = d.args;
      assert.ok(rows.length > 0, `${w.id} draws a table with no rows`);
      const columns = (opts && opts.columns) || [];
      const right = rightOf(rows, columns);
      for (let i = 1; i < columns.length; i++) {
        assert.ok(!(right[i - 1] && !right[i]),
          `${w.id}: "${columns[i].label}" runs into "${columns[i - 1].label}"`);
      }
    }
  }
});

test('16: Last UTC day (status) and Last bar (trend) are right-aligned', async () => {
  const columnsOf = async (id) => (await run(id)).draws.find((d) => d.kind === 'table').args[1].columns;
  for (const [id, label] of [['alpha-home-status', 'Last UTC day'], ['alpha-home-trend', 'Last bar']]) {
    assert.equal((await columnsOf(id)).find((c) => c.label === label).align, 'right', id);
  }
});

test('17: with no key release, week says so; with no earnings due, earnings say so; neither draws a table', async () => {
  const over = {
    '/api/economic-calendar': [{ datetime: '2026-12-11T14:00:00', event: 'Crude Oil Inventories', consensus: '1.2M', previous: '0.9M' }],
    '/api/screener': screenerAnswer([screenerRow('AAPL', 'stock', { days_to_earnings: 30, next_earnings_date: '2027-01-07' })]),
  };
  const week = await run('alpha-home-week', over);
  assert.equal(week.error, null);
  assert.deepEqual(texts(week), ['Key US releases', 'No key US releases this week.']);
  const earnings = await run('alpha-home-earnings', over);
  assert.equal(earnings.error, null);
  assert.deepEqual(texts(earnings), ['No earnings this week for your markets.',
    "Earnings dates are the screener's current values; past dates are not kept."]);
  assert.equal(week.draws.filter((d) => d.kind === 'table').length, 0);
  assert.equal(earnings.draws.filter((d) => d.kind === 'table').length, 0);
});

test('17b: earnings with no universe says how to make one and draws no table', async () => {
  const r = await run('alpha-home-earnings', { '/api/data': [] });
  assert.equal(r.error, null);
  assert.deepEqual(texts(r), ['Your markets show here after the first scan. The daily scan makes it. To start one now: ALPHA, System, Scan now.',
    "Earnings dates are the screener's current values; past dates are not kept."]);
  assert.equal(r.draws.filter((d) => d.kind === 'table').length, 0);
});

test('18: trend with only null forecasts says no market has one and draws no table', async () => {
  const r = await run('alpha-home-trend', { '/api/data/alpha_trend/rows': tables() });
  assert.equal(r.error, null);
  assert.ok(texts(r).includes('No market has a forecast yet.'));
  assert.equal(r.draws.filter((d) => d.kind === 'table').length, 0);
});

test('18b: volatility with only null percentiles, or no universe, draws no table and says so', async () => {
  const nulls = tables({ rows: [{ time: '2026-12-04', aapl: null, btc_usd: null }] });
  const gone = { __error: 'no dataset named alpha_universe' };
  for (const over of [{ '/api/data/alpha_vol_pct/rows': nulls }, { '/api/data/alpha_universe/rows': gone }]) {
    const r = await run('alpha-home-vol', over);
    assert.equal(r.error, null);
    assert.ok(texts(r).includes('No market has a volatility reading yet.'), JSON.stringify(texts(r)));
    assert.equal(r.draws.filter((d) => d.kind === 'table').length, 0);
  }
});

test('19: a widget without its table says where to start a scan, and none names a command', async () => {
  const START = 'The daily scan makes it. To start one now: ALPHA, System, Scan now.';
  const none = Object.fromEntries(Object.keys(answers).filter((path) => path.endsWith('/rows'))
    .map((path) => [path, { __error: 'no dataset named ' + path.split('/').at(-2) }]));
  for (const name of ['breadth', 'trend', 'matches', 'earnings', 'things', 'small-charts', 'news', 'status', 'momentum',
    'vol', 'unusual']) {
    const r = await run('alpha-home-' + name, { ...none, '/api/data': [] });
    assert.equal(r.error, null, name);
    assert.equal(texts(r).filter((t) => t.endsWith('. ' + START)).length, 1, name);
  }
  for (const w of board.widgets) assert.ok(!w.code.includes('alpha-terminal scan'), w.id);
});
