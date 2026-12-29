// The Home status widget on fake data library answers.
// Why: it is the first shipped widget, and shows what a later widget test looks like.
import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDash, runWidget } from './harness.mjs';
import { answers, tableOf, withEngine } from './fixtures.mjs';

const board = JSON.parse(fs.readFileSync(process.env.ALPHA_BOARD_JSON, 'utf8'));
const code = board.widgets.find((w) => w.id === 'alpha-home-status').code;
const plain = (v) => JSON.parse(JSON.stringify(v));

test('it lists our tables with the last UTC day each holds', async () => {
  const { draws, error } = await runWidget(loadDash(answers), code);
  assert.equal(error, null);
  const tables = draws.filter((d) => d.kind === 'table');
  assert.equal(tables.length, 1);
  assert.deepEqual(plain(tables[0].args[0]), [{ table: 'alpha_universe', rows: 1, last: '2026-12-07' }]);
  // The long text under it would else shrink the table to nothing.
  assert.equal(tables[0].el.style.minHeight, '140px');
});

test('a table is listed under its title', async () => {
  const [entry] = answers['/api/data'];
  const data = { ...answers, '/api/data': [{ ...entry, symbol: 'alpha_mom_rank', name: 'Home: momentum rank' }] };
  const { draws, error } = await runWidget(loadDash(data), code);
  assert.equal(error, null);
  assert.deepEqual(plain(draws.find((d) => d.kind === 'table').args[0]).map((r) => r.table), ['Home: momentum rank']);
});

test('with no Home table it says how to make one', async () => {
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data': [] }), code);
  assert.equal(error, null);
  assert.equal(draws.filter((d) => d.kind === 'table').length, 0);
  assert.equal(draws[0].kind, 'text');
  assert.equal(draws[0].args[0], 'No Home tables yet. The daily scan makes it. To start one now: ALPHA, System, Scan now.');
});

test('with the honest engine off it says so first, and the tables still follow', async () => {
  const data = withEngine({ engine_ours: 0, engine_version: 0, plugin_errors: 1 });
  const { draws, error } = await runWidget(loadDash(data), code);
  assert.equal(error, null);
  assert.equal(draws[0].kind, 'text');
  assert.match(draws[0].args[0], /^Honest engine is OFF/);
  assert.match(draws[0].args[0], /\/api\/alpha\/health/);
  const firstTable = draws.findIndex((d) => d.kind === 'table');
  assert.ok(firstTable > 0);
});

test('a plug-in error alone also says so, even with our engine on', async () => {
  const data = withEngine({ engine_ours: 1, engine_version: 1, plugin_errors: 2 });
  const { draws } = await runWidget(loadDash(data), code);
  assert.match(draws[0].args[0], /^Honest engine is OFF/);
});

test('with the honest engine on it draws no warning', async () => {
  const data = withEngine({ engine_ours: 1, engine_version: 1, plugin_errors: 0 });
  const { draws, error } = await runWidget(loadDash(data), code);
  assert.equal(error, null);
  assert.equal(draws.filter((d) => /Honest engine is OFF/.test(String(d.args[0]))).length, 0);
  assert.equal(draws.filter((d) => d.kind === 'table').length, 1);
});

test('with no alpha_engine table it draws nothing extra and raises nothing', async () => {
  const { draws, error } = await runWidget(loadDash(answers), code);
  assert.equal(error, null);
  assert.equal(draws.filter((d) => /Honest engine is OFF/.test(String(d.args[0]))).length, 0);
});

test('one line says what the bars library holds, before the page lines', async () => {
  const data = {
    ...answers,
    '/api/data': [...answers['/api/data'], { symbol: 'alpha_bars_library', name: 'alpha_bars_library',
      kind: 'series', rows: 1, first_ts: 1796601600, last_ts: 1796601600, folder: 'ALPHA Home' }],
    '/api/data/alpha_bars_library/rows': tableOf([{ time: '2026-12-07', markets: 342 }]),
  };
  const { draws, error } = await runWidget(loadDash(data), code);
  assert.equal(error, null);
  const texts = draws.filter((d) => d.kind === 'text').map((d) => d.args[0]);
  assert.equal(texts.indexOf('Bars library: 342 markets without the small stocks, to 2026-12-07'), 0);
  assert.equal(texts.length, 4);
  const [table] = draws.filter((d) => d.kind === 'table');
  assert.deepEqual(plain(table.args[0]).map((r) => r.table), ['alpha_universe']);
  const without = (await runWidget(loadDash(answers), code)).draws;
  assert.ok(!without.some((d) => String(d.args[0]).startsWith('Bars library')));
});

test('the footer holds the movers explanation once, only with the page lines', async () => {
  const withTable = (await runWidget(loadDash(answers), code)).draws.filter((d) => d.kind === 'text').map((d) => d.args[0]);
  const long = withTable.filter((t) => t.includes('London prices are in pence'));
  assert.equal(long.length, 1);
  assert.equal(long[0],
    'Movers: the screener gives no currency, and London prices are in pence, so only US-listed stocks and ETFs ' +
    '(NASDAQ, NYSE, AMEX, CBOE) are shown. 24h change is not a session change. A name with no price or volume ' +
    'is under the floor. To see every name, open MARKETS > SCREENER and sort by 24h %, Rel vol or 52w high %.');
  assert.equal(withTable.at(-1), long[0]);
  const none = (await runWidget(loadDash({ ...answers, '/api/data': [] }), code)).draws;
  assert.ok(!none.some((d) => String(d.args[0]).includes('London prices are in pence')));
});

const withRepeat = (row) => ({ ...answers,
  '/api/data/alpha_repeat/rows': tableOf([{ time: '2026-12-08', run: 12, ...row }]) });
const repeatLine = async (row) => {
  const { draws, error } = await runWidget(loadDash(withRepeat(row)), code);
  assert.equal(error, null);
  const found = draws.filter((d) => String(d.args[0]).startsWith('Repeat check'));
  assert.equal(found.length, 1);
  return found[0];
};

test('a repeat with the same figures is a quiet line', async () => {
  const line = await repeatLine({ same: 1, version: 19, stored_version: 18 });
  assert.equal(line.args[0], 'Repeat check: run 12 gave the same figures');
  assert.equal(line.el.style.color, undefined);
});

test('a repeat with other figures gives both values in the warning colour', async () => {
  const line = await repeatLine({ same: 0, figure: 1, digits: 2, now: 0.41, stored: 0.52, version: 19, stored_version: 19 });
  assert.equal(line.args[0],
    'Repeat check: run 12 gave other figures (Sharpe 0.41, stored 0.52). The data or the engine changed.');
  assert.equal(line.el.style.color, 'the down colour');
});

test('a repeat on another engine names the versions; a value that is not there is named too', async () => {
  const line = await repeatLine({ same: 0, figure: 5, digits: 2, stored: 1.5, version: 19, stored_version: 18 });
  assert.equal(line.args[0], 'Repeat check: run 12 gave other figures (profit factor not defined, stored 1.50). ' +
    'The engine changed from version 18 to 19.');
});

test('a repeat that failed gives its reason letter for letter; an older table has none', async () => {
  // The hex is the UTF-8 of the reason, as `test_home_repeat.py` reads it back from the real library.
  const line = await repeatLine({ x_4772c3b6c39f653a206e6f20626172732c2035302064617973: 1 });
  assert.equal(line.args[0], 'Repeat check: run 12 could not be repeated. Größe: no bars, 50 days');
  assert.equal((await repeatLine({})).args[0], 'Repeat check: run 12 could not be repeated.');
});

const older = (run, now, more = 0) => ({ time: `2000-01-0${run + 1}`, run, same: 0, figure: 1, digits: 2, now,
  stored: -1.7, version: 19, stored_version: 19, more });
const repeatLines = async (rows) => {
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_repeat/rows': tableOf(rows) }), code);
  assert.equal(error, null);
  return draws.filter((d) => /^(Repeat check|Still different|\d+ more)/.test(String(d.args[0])));
};
const newest = { time: '2026-12-08', run: 2, same: 1, version: 19, stored_version: 19, more: 0 };

test('a run that still differs keeps its line under the newest repeat', async () => {
  const lines = await repeatLines([older(1, -1.66), newest]);
  assert.deepEqual(lines.map((d) => d.args[0]),
    ['Repeat check: run 2 gave the same figures', 'Still different: run 1 (Sharpe -1.66, stored -1.70).']);
  assert.equal(lines[0].el.style.color, undefined);
  assert.equal(lines[1].el.style.color, 'the down colour');
});

test('the runs that are left out are counted once, after the last of them', async () => {
  const lines = await repeatLines([older(1, -1.66, 3), older(3, null, 3), { ...newest, more: 3 }]);
  assert.deepEqual(lines.slice(1).map((d) => d.args[0]), ['Still different: run 1 (Sharpe -1.66, stored -1.70).',
    'Still different: run 3 (Sharpe not defined, stored -1.70).', '3 more.']);
});

test('one row gives the line of today only', async () => {
  const lines = await repeatLines([newest]);
  assert.deepEqual(lines.map((d) => d.args[0]), ['Repeat check: run 2 gave the same figures']);
});

test('the tables with a line, a key date or a widget of their own are not listed', async () => {
  const entry = (name) => ({ symbol: name, name, kind: 'series', rows: 1, first_ts: 946771200,
    last_ts: 946771200, folder: 'ALPHA Home' });
  const data = { ...answers, '/api/data': [...answers['/api/data'], entry('alpha_follows'), entry('alpha_matches'),
    entry('alpha_repeat'), entry('alpha_short_history')] };
  const { draws, error } = await runWidget(loadDash(data), code);
  assert.equal(error, null);
  const [table] = draws.filter((d) => d.kind === 'table');
  assert.deepEqual(plain(table.args[0]).map((r) => r.table), ['alpha_universe']);
});
