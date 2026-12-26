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
});

test('with no Home table it says how to make one', async () => {
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data': [] }), code);
  assert.equal(error, null);
  assert.equal(draws.filter((d) => d.kind === 'table').length, 0);
  assert.equal(draws[0].kind, 'text');
  assert.equal(draws[0].args[0], 'No Home tables yet. Run: alpha-terminal scan');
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
  assert.equal(texts.indexOf('Bars library: 342 markets, to 2026-12-07'), 0);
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
