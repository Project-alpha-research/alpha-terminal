// The Home research runs widget on fake `alpha_runs` answers.
// Why: it only picks and formats the fields of the table the ledger writes; each test feeds one
// exact shape and checks what is drawn, and that a missing table says how to make one.
import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDash, runWidget } from './harness.mjs';
import { answers, tableOf } from './fixtures.mjs';

const board = JSON.parse(fs.readFileSync(process.env.ALPHA_BOARD_JSON, 'utf8'));
const code = board.widgets.find((w) => w.id === 'alpha-home-runs').code;
const plain = (v) => JSON.parse(JSON.stringify(v));
const texts = (r) => r.draws.filter((d) => d.kind === 'text').map((d) => d.args[0]);

// Run 9 a walk-forward on BTC/USD that flags look-ahead; run 8 with costs off; run 7 failed.
const three = tableOf([
  { time: '2000-01-08', run: 7, kind: 1, bars_from: 20200101, bars_to: 20221231, error: 1,
    m_aapl: 1, m_btc_usd: null },
  { time: '2000-01-09', run: 8, kind: 2, bars_from: 20200101, bars_to: 20221231, sharpe: 0.3,
    dsr: 0.5, trials: 4, costs_on: 0, lookahead: 0, m_aapl: 1, m_btc_usd: null },
  { time: '2000-01-10', run: 9, kind: 3, bars_from: 20200101, bars_to: 20221231, sharpe: 1.234,
    dsr: 0.414, trials: 12, costs_on: 1, cost_pct: 0.1, lookahead: 2, earlier_sharpe: 0.5,
    recent_sharpe: 1.4, m_aapl: null, m_btc_usd: 1 },
]);
const withRuns = { ...answers, '/api/data/alpha_runs/rows': three };

test('10: it draws the latest runs newest first, with the readings and no verdict', async () => {
  const { draws, error } = await runWidget(loadDash(withRuns), code);
  assert.equal(error, null);
  const tables = draws.filter((d) => d.kind === 'table');
  assert.equal(tables.length, 1);
  const rows = plain(tables[0].args[0]);
  assert.deepEqual(rows.map((r) => r.run), [9, 8, 7]);
  const [nine, eight, seven] = rows;
  assert.deepEqual([nine.kind, nine.market, nine.bars], ['Walk-forward', 'BTC/USD', '2020-01-01 to 2022-12-31']);
  assert.deepEqual([nine.sharpe, nine.deflated, nine.trials, nine.costs],
    ['1.23', '41%', '12', '0.10% a side']);
  assert.deepEqual([nine.lookahead, nine.earlier, nine.recent], ['suspected', '0.50', '1.40']);
  assert.equal(eight.kind, 'Monte Carlo');
  assert.equal(eight.costs, 'off');
  assert.equal(eight.lookahead, 'none');
  assert.deepEqual([eight.earlier, eight.recent], ['–', '–']); // a run without halves
  assert.equal(seven.sharpe, 'failed');
  for (const key of ['deflated', 'trials', 'costs', 'lookahead', 'earlier', 'recent']) {
    assert.equal(seven[key], '–', key);
  }
  const columns = tables[0].args[1].columns;
  assert.deepEqual(plain(columns.map((c) => c.label)), ['Run', 'Market', 'Kind', 'Sharpe', 'Look-ahead',
    'Costs', 'Deflated', 'Trials', 'Earlier', 'Recent', 'Bars']);
  const tone = columns.find((c) => c.key === 'lookahead').tone;
  assert.equal(tone('suspected'), 'down');
  assert.equal(tone('none'), null);
  assert.ok(columns.filter((c) => c.key !== 'lookahead').every((c) => !c.tone));
  const last = texts({ draws }).at(-1);
  assert.ok(last.includes('Readings, not verdicts'));
  assert.ok(last.includes('with more tries'));
});

test('10a: a run not checked for look-ahead does not look like a clean one', async () => {
  const runs = tableOf([-1, 0, 3].map((lookahead, i) => (
    { time: `2000-01-0${i + 2}`, run: i + 1, kind: 1, sharpe: 0.3, lookahead, m_aapl: 1 })));
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': runs }), code);
  assert.equal(error, null);
  const rows = plain(draws.find((d) => d.kind === 'table').args[0]);
  assert.deepEqual(rows.map((r) => r.lookahead), ['suspected', 'none', 'not checked']);
});

test('10b: only the last 20 runs are drawn', async () => {
  const many = tableOf(Array.from({ length: 25 }, (_, i) => ({
    time: '2000-01-02', run: i + 1, kind: 1, sharpe: 0.1, m_aapl: 1 })));
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': many }), code);
  assert.equal(error, null);
  assert.deepEqual(plain(draws.find((d) => d.kind === 'table').args[0].map((r) => r.run)),
    Array.from({ length: 20 }, (_, i) => 25 - i));
});

test('10c: a Setup Lab row is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: 4, m_spy: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Setup Lab');
});

test('10d: a setup scan row is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: 6, m_library: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  const [row] = draws.find((d) => d.kind === 'table').args[0];
  assert.deepEqual([row.kind, row.market], ['Setup scan', 'LIBRARY']);
});

test('10e: a when-it-works row is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: 8, m_spy: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'When it works');
});

test('10f: a row of a setup on many markets is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: 9, m_library: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Setup on many markets');
});

test('10g: a setup trade row is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: 11, m_spy: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Setup trade');
});

test('10h: a row of a setup beside its comparisons is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: 12, m_spy: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Setup beside comparisons');
});

test('10i: an event days row is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: 13, m_spy: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Event days');
});

test('10j: a row of a rule taken apart is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: 14, m_spy: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Rule taken apart');
});

test('10k: an eye test row is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: 15, m_library: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Eye test');
});

test('10l: a row of a candle table is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: 16, m_spy: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Candle table');
});

test('10m: a row that asks what a new ranking adds is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: null, k_adds_anything: 1, m_panel_stock: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Adds anything');
});

test('10n: a lookalike row and an unusual-now row are named', async () => {
  const two = tableOf([{ time: '2000-01-02', run: 1, kind: null, k_lookalike: 1, k_unusual: null,
    m_spy: 1, m_home: null },
    { time: '2000-01-03', run: 2, kind: null, k_lookalike: null, k_unusual: 1,
    m_spy: null, m_home: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': two }), code);
  assert.equal(error, null);
  assert.deepEqual(plain(draws.find((d) => d.kind === 'table').args[0].map((r) => [r.kind, r.market])),
    [['Unusual now', 'HOME'], ['Lookalike', 'SPY']]);
});

test('10o: a market study row is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: null, k_market_study: 1, m_spy_gld: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Market study');
});

test('10o: a row of a mix of ideas is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: null, k_mix: 1, m_mix: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  const [row] = draws.find((d) => d.kind === 'table').args[0];
  assert.deepEqual([row.kind, row.market], ['Mix', 'MIX']);
});

test('10p: a row of a ranking of the markets is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: null, k_rank_markets: 1, m_panel_stock: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Rank markets');
});

test('10q: a forecast row is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: null, k_forecast: 1, m_spy: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  const [row] = draws.find((d) => d.kind === 'table').args[0];
  assert.deepEqual([row.kind, row.market], ['Forecast', 'SPY']);
});

test('20: a panel row is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: 5, m_panel_stock: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  const [row] = draws.find((d) => d.kind === 'table').args[0];
  assert.deepEqual([row.kind, row.market], ['Many markets at once', 'All stocks']);
});

test('20b: a rank account row is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: null, k_rank_account: 1, m_panel_stock: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Rank account');
});

test('20c: a pair trade row is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: null, k_pair_trade: 1, m_gld_slv: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Pair trade');
});

test('21: a harder look is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: 7, m_spy: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Harder look');
});

test('22: a closer look is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: 10, m_spy: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Closer look');
});

test('10p: a savings plan is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: null, k_grow: 1, m_spy: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Savings plan');
});

test('23: a kind without a number is named by its k_ column', async () => {
  const two = tableOf([
    { time: '2000-01-02', run: 1, kind: null, k_made_up_kind: 1, m_spy: 1 },
    { time: '2000-01-03', run: 2, kind: 1, k_made_up_kind: null, m_spy: 1 },
    { time: '2000-01-04', run: 3, kind: null, k_made_up_kind: null, m_spy: 1 },
  ]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': two }), code);
  assert.equal(error, null);
  assert.deepEqual(plain(draws.find((d) => d.kind === 'table').args[0].map((r) => r.kind)),
    ['–', 'Backtest', 'Made up kind']);
});

test('10p: a search for shapes is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: null, k_mine_shapes: 1, m_library: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Mined shapes');
});

test('10q: a portfolio test is named', async () => {
  const one = tableOf([{ time: '2000-01-02', run: 1, kind: null, k_portfolio_test: 1, m_panel_list: 1 }]);
  const { draws, error } = await runWidget(loadDash({ ...answers, '/api/data/alpha_runs/rows': one }), code);
  assert.equal(error, null);
  assert.equal(draws.find((d) => d.kind === 'table').args[0][0].kind, 'Portfolio test');
});

test('10r: a walk-forward without halves shows a dash twice', async () => {
  const { draws, error } = await runWidget(loadDash(answers), code); // its run 2 is a walk-forward
  assert.equal(error, null);
  const [row] = draws.find((d) => d.kind === 'table').args[0];
  assert.deepEqual([row.kind, row.earlier, row.recent], ['Walk-forward', '–', '–']);
});

test('11: with no runs table it says so and draws no error', async () => {
  const missing = { ...answers, '/api/data/alpha_runs/rows': { __error: 'no dataset named alpha_runs' } };
  const { draws, error } = await runWidget(loadDash(missing), code);
  assert.equal(error, null);
  assert.deepEqual(texts({ draws }), [
    'No research runs yet. Run a backtest in the IDE, or ask the assistant to test an idea.']);
  assert.equal(draws.filter((d) => d.kind !== 'text').length, 0);
});

test('11b: any other failure of the table call is not hidden', async () => {
  const broken = { ...answers, '/api/data/alpha_runs/rows': { __error: 'the disk is gone' } };
  const { error } = await runWidget(loadDash(broken), code);
  assert.equal(error, 'the disk is gone');
});

test('14: the status widget lists no alpha_runs and its footer date ignores that table', async () => {
  const status = board.widgets.find((w) => w.id === 'alpha-home-status').code;
  const entry = (name, last_ts) => ({ symbol: name, name, kind: 'series', rows: 1,
    first_ts: 946771200, last_ts, folder: 'ALPHA Home' });
  const trend = entry('alpha_trend', 1796515200);
  const runs = entry('alpha_runs', 946857600); // 2000-01-03
  const list = (entries) => ({ ...answers, '/api/data': entries });
  const withRunsListed = await runWidget(loadDash(list([trend, runs])), status);
  assert.equal(withRunsListed.error, null);
  const tables = withRunsListed.draws.filter((d) => d.kind === 'table');
  assert.equal(tables.length, 1);
  assert.deepEqual(plain(tables[0].args[0].map((r) => r.table)), ['alpha_trend']);
  const cells = JSON.stringify(plain(tables[0].args[0]));
  assert.ok(!cells.includes('alpha_runs') && !cells.includes('2000-'));
  // The page footer is what the same listing gives without the runs table.
  const alone = await runWidget(loadDash(list([trend])), status);
  assert.deepEqual(texts(withRunsListed), texts(alone));
  assert.ok(!texts(withRunsListed).some((t) => t.includes('2000-')));
});
