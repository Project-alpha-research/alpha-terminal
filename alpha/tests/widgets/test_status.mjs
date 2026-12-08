// The Home status widget on fake data library answers.
// Why: it is the first shipped widget, and shows what a later widget test looks like.
import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDash, runWidget } from './harness.mjs';
import { answers } from './fixtures.mjs';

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
