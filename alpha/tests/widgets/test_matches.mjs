// The Home matches widget on fake `alpha_matches` answers.
// Why: it only words the fields of the table the scan writes; each test feeds one exact shape and
// checks the words that are drawn.
import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDash, runWidget } from './harness.mjs';
import { answers, tableOf } from './fixtures.mjs';

const board = JSON.parse(fs.readFileSync(process.env.ALPHA_BOARD_JSON, 'utf8'));
const widget = board.widgets.find((w) => w.id === 'alpha-home-matches');
const texts = (r) => r.draws.filter((d) => d.kind === 'text').map((d) => d.args[0]);
const NOW = { now: '2026-12-28T01:00:00Z' };
const run = (rows, when = NOW) =>
  runWidget(loadDash({ ...answers, '/api/data/alpha_matches/rows': rows }), widget.code, when);
const ALWAYS = 'A match is not a reason to buy.';
const at = (day) => Date.parse(day) / 1000;
const THURSDAY = at('2026-12-24');

const three = tableOf([
  { time: '2000-01-02', ideas: 3, matches: 1, bar_day: THURSDAY, stale: 0, n_1_pullback: 1, m_spy: 1,
    n_2_two_bar_low: null, m_btc_usd: null, n_3_broken: null },
  { time: '2000-01-03', ideas: 3, matches: 0, bar_day: at('2026-12-27'), stale: 0, n_1_pullback: null, m_spy: null,
    n_2_two_bar_low: 1, m_btc_usd: 1, n_3_broken: null },
  { time: '2000-01-04', ideas: 3, matches: -1, bar_day: null, stale: 0, n_1_pullback: null, m_spy: 1,
    n_2_two_bar_low: null, m_btc_usd: null, n_3_broken: 1 },
]);

test('a match is named with its market and its bar, then what was looked at', async () => {
  const r = await run(three);
  assert.equal(r.error, null);
  assert.deepEqual(texts(r), ['Pullback on SPY, bar of 2026-12-24', '3 looked at, 1 could not be read.', ALWAYS]);
  assert.equal(r.draws.length, 3);
});

test('a match on an old bar says so', async () => {
  const r = await run(tableOf([
    { time: '2000-01-02', ideas: 2, matches: 1, bar_day: at('2026-12-27'), stale: 0, n_1_dip: 1, m_eth_usd: 1, n_2_pullback: null, m_spy: null },
    { time: '2000-01-03', ideas: 2, matches: 1, bar_day: at('2026-12-21'), stale: 1, n_1_dip: null, m_eth_usd: null, n_2_pullback: 1, m_spy: 1 },
  ]));
  assert.deepEqual(texts(r), ['Dip on ETH/USD, bar of 2026-12-27', 'Pullback on SPY, bar of 2026-12-21, old bar',
    '2 looked at.', ALWAYS]);
});

test('a name the library cannot spell is shown by its number', async () => {
  const r = await run(tableOf([{ time: '2000-01-02', ideas: 1, matches: 1, bar_day: THURSDAY, stale: 0, n_1: 1, m_spy: 1 }]));
  assert.equal(texts(r)[0], 'Idea 1 on SPY, bar of 2026-12-24');
});

test('no match, and no match with a rule that could not be read', async () => {
  const none = { time: '2000-01-02', ideas: 1, matches: 0, bar_day: THURSDAY, stale: 0, n_1_a: 1, m_spy: 1 };
  assert.deepEqual(texts(await run(tableOf([none]))),
    ['No saved setup matches on the newest bar (1 looked at).', ALWAYS]);
  const failed = { time: '2000-01-03', ideas: 2, matches: -1, stale: 0, n_2_b: 1, m_spy: 1 };
  assert.deepEqual(texts(await run(tableOf([{ ...none, ideas: 2 }, failed]))),
    ['No saved setup matches on the newest bar (2 looked at, 1 could not be read).', ALWAYS]);
});

test('setups that a stopped scan did not reach are counted', async () => {
  const row = { time: '2000-01-02', ideas: 1, matches: 0, bar_day: THURSDAY, stale: 0, n_1_a: 1, m_spy: 1, left_out: 2 };
  assert.deepEqual(texts(await run(tableOf([row]))),
    ['No saved setup matches on the newest bar (1 looked at, 2 not looked at).', ALWAYS]);
  assert.deepEqual(texts(await run(tableOf([{ ...row, matches: 1 }]))),
    ['A on SPY, bar of 2026-12-24', '1 looked at, 2 not looked at.', ALWAYS]);
});

test('no saved setup, and no table, each say what to do', async () => {
  const empty = await run(tableOf([{ time: '2000-01-02', ideas: 0 }]));
  assert.equal(empty.error, null);
  assert.deepEqual(texts(empty), ['No saved setups yet. Ask the assistant: save this setup as <name>.', ALWAYS]);
  const missing = await run({ __error: 'no dataset named alpha_matches' });
  assert.equal(missing.error, null);
  assert.deepEqual(texts(missing), ['No matches table yet. The daily scan makes it. To start one now: ALPHA, System, Scan now.', ALWAYS]);
  assert.equal((await run({ __error: 'the disk is gone' })).error, 'the disk is gone');
});

test('the age is that of the newest bar, where the common text has it', async () => {
  if (!widget.code.includes('function alphaAge')) return;
  const ages = (r) => r.draws.filter((d) => d.kind === 'number').map((d) => d.args[0]);
  assert.deepEqual(ages(await run(three, { now: '2027-01-02T01:00:00Z' })), [6]);
  assert.deepEqual(ages(await run(three)), []);
});

test('at phone width it is lines of text, which wrap', async () => {
  assert.ok((await run(three)).draws.every((d) => d.kind === 'text'));
  assert.deepEqual([widget.w, widget.h], [6, 4]);
});
