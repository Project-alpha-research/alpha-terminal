// The Home board against their dashboard: it must survive `dashClean` unchanged, stay inside
// their limits, and each widget must run once without an error.
// Why: the board is stored data that their dashboard cleans without a word, so a board that
// would be cut or changed has to fail here first. The board comes from Python's `build_board()`.
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDash, runWidget } from './harness.mjs';
import { answers } from './fixtures.mjs';

const boardFile = process.env.ALPHA_BOARD_JSON;
assert.ok(boardFile, 'ALPHA_BOARD_JSON must name the board written by build_board().');
const board = JSON.parse(fs.readFileSync(boardFile, 'utf8'));
const plain = (v) => JSON.parse(JSON.stringify(v));

test('their dashClean keeps the board as it is', () => {
  const dash = loadDash(answers);
  const doc = { version: 1, current: board.id, boards: [board] };
  assert.deepEqual(plain(dash.dashClean(doc)), doc);
});

test('the limits we copied are the ones their dashboard states', () => {
  const dash = loadDash(answers);
  assert.equal(dash.DASH_CODE_MAX, 60000);
  const limits = path.join(path.dirname(boardFile), 'limits.json');
  if (fs.existsSync(limits)) {
    const ours = JSON.parse(fs.readFileSync(limits, 'utf8'));
    assert.equal(ours.DASH_CODE_MAX, dash.DASH_CODE_MAX);
    assert.deepEqual(ours.DASH_EVERY, plain(dash.DASH_EVERY).map(([seconds]) => seconds));
  }
});

test('each widget stays inside the code limit', () => {
  const dash = loadDash(answers);
  for (const w of board.widgets) assert.ok(w.code.length <= dash.DASH_CODE_MAX, `${w.id} is too long`);
});

test('each widget runs once and the board stays inside the call limits', async () => {
  let perMinute = 0;
  for (const w of board.widgets) {
    const dash = loadDash(answers);
    const { calls, error } = await runWidget(dash, w.code);
    assert.equal(error, null, `${w.id}: ${error}`);
    assert.ok(calls.length <= dash.DASH_CALLS_PER_WIDGET, `${w.id} asks ${calls.length} calls a run`);
    perMinute += calls.length * Math.max(1, w.every ? 60 / w.every : 1);
  }
  const limit = loadDash(answers).DASH_CALLS_PER_BOARD;
  assert.ok(perMinute <= limit, `the board asks ${perMinute} calls a minute; their limit is ${limit}`);
});

// Their table is a flex child that can shrink to nothing (`.w-table{flex:1 1 auto;min-height:0}` in dash.js),
// so two tables in one box crowd each other, even with the least height `alphaRows` sets. The rule is one table a widget; see widgets/README.md.
test('no widget draws more than one table', async () => {
  for (const w of board.widgets) {
    const { draws, error } = await runWidget(loadDash(answers), w.code);
    assert.equal(error, null, `${w.id}: ${error}`);
    const n = draws.filter((d) => d.kind === 'table').length;
    assert.ok(n <= 1, `${w.id} draws ${n} tables`);
  }
});

test('each table keeps a height of its own when the text under it fills the box', async () => {
  let seen = 0;
  for (const w of board.widgets) {
    const { draws } = await runWidget(loadDash(answers), w.code);
    for (const d of draws.filter((x) => x.kind === 'table')) {
      assert.equal(d.el.style.minHeight, '140px', w.id);
      seen += 1;
    }
  }
  assert.ok(seen > 0);
});
