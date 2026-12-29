// How old the data on Home is: `alphaAge` of `_common.js`, and the widgets that call it.
// Why: a scan that stopped leaves its last tables on the board, and nothing on them looks wrong.
import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDash, runWidget } from './harness.mjs';
import { answers, tableOf } from './fixtures.mjs';

const board = JSON.parse(fs.readFileSync(process.env.ALPHA_BOARD_JSON, 'utf8'));
const codeOf = (id) => board.widgets.find((w) => w.id === id).code;
const plain = (v) => JSON.parse(JSON.stringify(v));
const LABEL = 'days old: old data';
const ages = (r) => r.draws.filter((d) => d.kind === 'number' && d.args[1].label === LABEL);

// The table each widget takes the day from, and its newest day in the fixtures.
const WIDGETS = [
  ['alpha-home-trend', 'alpha_trend', '2026-12-06'],
  ['alpha-home-momentum', 'alpha_mom_rank', '2026-12-04'],
  ['alpha-home-vol', 'alpha_vol_pct', '2026-12-04'],
  ['alpha-home-things', 'alpha_things', '2026-12-04'],
  ['alpha-home-breadth', 'alpha_breadth', '2026-12-04'],
  ['alpha-home-small-charts', 'alpha_small_charts', '2026-12-07'],
];
const after = (day, days, clock) => new Date(Date.parse(day) + days * 86400000).toISOString().slice(0, 10) + clock;

for (const [id, table, newest] of WIDGETS) {
  test(`${id}: a table 6 days old says so first and in red, one 5 days old does not`, async () => {
    for (const clock of ['T00:00:00Z', 'T23:59:59Z']) {
      const old = await runWidget(loadDash(answers), codeOf(id), { now: after(newest, 6, clock) });
      assert.equal(old.error, null);
      assert.deepEqual(plain({ kind: old.draws[0].kind, args: old.draws[0].args }), { kind: 'number', args: [6, { label: LABEL, tone: 'down', decimals: 0 }] });
      assert.equal(ages(old).length, 1);
      const fresh = await runWidget(loadDash(answers), codeOf(id), { now: after(newest, 5, clock) });
      assert.equal(fresh.error, null);
      assert.equal(ages(fresh).length, 0);
    }
  });

  test(`${id}: without its table it shows its usual sentence and no age`, async () => {
    const gone = { ...answers, [`/api/data/${table}/rows`]: { __error: `no dataset named ${table}` } };
    if (id === 'alpha-home-things') gone['/api/data/alpha_data_check/rows'] = { __error: 'no dataset named alpha_data_check' };
    const r = await runWidget(loadDash(gone), codeOf(id), { now: '2027-06-01T00:00:00Z' });
    assert.equal(r.error, null);
    assert.equal(r.draws[0].kind, 'text');
    assert.match(r.draws[0].args[0], / yet\. The daily scan makes it\. To start one now: ALPHA, System, Scan now\.$/);
    assert.equal(ages(r).length, 0);
  });
}

test('things to know takes the day of the data check when the things table is not there', async () => {
  const gone = { ...answers, '/api/data/alpha_things/rows': { __error: 'no dataset named alpha_things' } };
  const r = await runWidget(loadDash(gone), codeOf('alpha-home-things'), { now: '2026-12-20T09:00:00Z' });
  assert.deepEqual(ages(r).map((d) => d.args[0]), [13]);
});

test('a table without rows gives no age', async () => {
  const empty = { ...tableOf([{ time: '2026-12-04', aapl: 1 }]), rows: [], nrows: 0 };
  const r = await runWidget(loadDash({ ...answers, '/api/data/alpha_vol_pct/rows': empty }), codeOf('alpha-home-vol'),
    { now: '2027-06-01T00:00:00Z' });
  assert.equal(r.error, null);
  assert.equal(ages(r).length, 0);
});
