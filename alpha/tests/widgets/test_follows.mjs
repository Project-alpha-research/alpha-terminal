// The Home followed ideas widget on fake `alpha_follows` answers.
// Why: it only words the fields of the table the scan writes; each test feeds one exact shape and
// checks what is drawn. `test_follow_table.py` holds the order and the figures of that table.
import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDash, runWidget } from './harness.mjs';
import { answers, tableOf } from './fixtures.mjs';

const board = JSON.parse(fs.readFileSync(process.env.ALPHA_BOARD_JSON, 'utf8'));
const widget = board.widgets.find((w) => w.id === 'alpha-home-follows');
const plain = (v) => JSON.parse(JSON.stringify(v));
const texts = (draws) => draws.filter((d) => d.kind === 'text').map((d) => d.args[0]);
const run = (body) => runWidget(loadDash(
  body ? { ...answers, '/api/data/alpha_follows/rows': body } : answers), widget.code);
const NOTHING = ['No followed ideas yet. Ask the assistant: follow my idea <name>.'];

test('one long idea and one without a position, in the order of the table', async () => {
  const { draws, error } = await run();
  assert.equal(error, null);
  const [table] = draws.filter((d) => d.kind === 'table');
  assert.deepEqual(plain(table.args[0]), [
    { idea: 'turn of the month', position: 'long', paper: '+2.86%', range: '-1.20% to +3.40%',
      days: '23', market: 'BTC/USD', last: '2026-12-07' },
    { idea: 'gap fade', position: 'none', paper: '-0.50%', range: '-2.00% to +2.00%',
      days: '4', market: 'AAPL', last: '2026-12-04' },
  ]);
  assert.equal(texts(draws)[0], 'Paper only. No order is sent.');
  assert.ok(draws.findIndex((d) => d.kind === 'table') < draws.findIndex((d) => d.kind === 'text'));
});

test('a short idea without costs says both; an idea with no day and no name to show has its number', async () => {
  const { draws, error } = await run(tableOf([
    { time: '2000-01-02', following: 1, days: 1, costs_on: 0, position: -1, paper_pct: 1, last: 20261207,
      m_spy: 1, n_1_a: 1, n_2: null },
    { time: '2000-01-03', following: 1, days: 0, costs_on: 1, position: null, paper_pct: null, last: null,
      m_spy: 1, n_1_a: null, n_2: 1 },
  ]));
  assert.equal(error, null);
  const [first, second] = plain(draws.find((d) => d.kind === 'table').args[0]);
  assert.deepEqual([first.position, first.paper, first.range], ['short', '+1.00% (not after costs)', '–']);
  assert.deepEqual([second.idea, second.position, second.paper, second.days, second.last], ['idea 2', '–', '–', '0', '–']);
});

test('a name is shown letter for letter from its column of bytes', async () => {
  // The hex is that of `test_follow_table.py`, where the same name goes through their import route.
  const { draws, error } = await run(tableOf([{ time: '2000-01-02', following: 1, days: 1, m_spy: 1,
    n_1_gr_e_50_day_v2: 1, x_1_4772c3b6c39f6520262035302d6461792c207632: 1 }]));
  assert.equal(error, null);
  const table = draws.find((d) => d.kind === 'table');
  assert.equal(table.args[0][0].idea, 'Größe & 50-day, v2');
  assert.equal(table.args[1].columns[3].label, 'Usual in the backtest');
  assert.match(texts(draws)[1], /over as many days as the idea is followed\.$/);
});

test('nothing followed: no table yet, or the one row the last unfollow leaves', async () => {
  for (const body of [{ __error: 'no dataset named alpha_follows' }, tableOf([{ time: '2000-01-02', following: 0 }])]) {
    const { draws, error } = await run(body);
    assert.equal(error, null);
    assert.deepEqual(texts(draws), NOTHING);
    assert.equal(draws.length, 1);
  }
});

test('any other failure of the table call is not hidden', async () => {
  assert.equal((await run({ __error: 'the disk is gone' })).error, 'the disk is gone');
});

test('on a phone the card takes the whole width and the idea and its position come first', async () => {
  // Their page gives each card one full column under 900 pixels and scrolls a wide table sideways.
  const css = fs.readFileSync(new URL('../../../lse_terminal/ui/static/dash/dash.css', import.meta.url), 'utf8');
  assert.match(css, /@media \(max-width: 900px\) \{\s*\.dash-grid \{ grid-template-columns: minmax\(0, 1fr\); \}/);
  const { draws } = await run();
  assert.deepEqual([...new Set(draws.map((d) => d.kind))], ['table', 'text']); // nothing with a width of its own
  const labels = plain(draws[0].args[1].columns.map((c) => c.label));
  assert.deepEqual(labels.slice(0, 3), ['Idea', 'Position now', 'Paper, after costs']);
});
