// The Home "Things to know" widget on fake table answers.
// Why: it only turns the codes of `alpha_things` and `alpha_data_check` into fixed sentences and
// adds the week's events, so each test feeds one exact shape and checks the sentences drawn.
import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDash, runWidget } from './harness.mjs';
import { answers as shared, tableOf } from './fixtures.mjs';

const board = JSON.parse(fs.readFileSync(process.env.ALPHA_BOARD_JSON, 'utf8'));
const code = board.widgets.find((w) => w.id === 'alpha-home-things').code;
const texts = (r) => r.draws.filter((d) => d.kind === 'text').map((d) => d.args[0]);
const NONE = { __error: 'no dataset named x' };
const emptyScreener = { as_of: '2026-12-08T14:30:00+00:00', count: 0, columns: [], data: [] };

// A plain week: no events and no earnings, so a case sees only the sentences it feeds.
const quiet = {
  ...shared,
  '/api/economic-calendar': [],
  '/api/screener': emptyScreener,
};

test('14: the codes of the latest bar become fixed sentences, then the data check', async () => {
  const answers = {
    ...quiet,
    '/api/data/alpha_universe/rows': tableOf([{ time: '2026-12-07', aapl: 1, msft: 1, btc_usd: 3 }]),
    '/api/data/alpha_things/rows': tableOf([{ time: '2026-12-04', aapl: 19, msft: 0, btc_usd: 64, eth_usd: 128 }]),
    '/api/data/alpha_data_check/rows': tableOf([{ time: '2026-12-07', nvda: 32 }]),
  };
  const r = await runWidget(loadDash(answers), code);
  assert.equal(r.error, null);
  const t = texts(r);
  assert.deepEqual(t.slice(0, 6), [
    'AAPL: the crash flag turned on at this bar.',
    'AAPL: opened above the last close by more than one average day\'s range.',
    'BTC/USD: the combined trend forecast turned up.',
    'ETH/USD: the combined trend forecast turned down.',
    'Data check',
    'NVDA: a one-day move over 50% up or 30% down. Check for a split that is not adjusted.',
  ]);
  for (const gone of ['no tested edge', 'Last completed bar', 'Bars are UTC']) {
    assert.ok(!t.some((x) => x.includes(gone)), gone);
  }
});

test('14b: a data-check code keeps its own bits: 1 and 2 are two findings', async () => {
  const answers = {
    ...quiet,
    '/api/data/alpha_things/rows': NONE,
    '/api/data/alpha_data_check/rows': tableOf([{ time: '2026-12-07', nvda: 3 }]),
  };
  const t = texts(await runWidget(loadDash(answers), code));
  assert.ok(t.includes('NVDA: doubled days were removed from its bars.'));
  assert.ok(t.includes('NVDA: bars at a time other than 00:00 UTC were removed.'));
});

test('15: this week gives the key releases and the earnings of the owner\'s markets', async () => {
  const answers = {
    ...shared,
    '/api/data/alpha_things/rows': tableOf([{ time: '2026-12-04', aapl: 0, btc_usd: 0 }]),
    '/api/screener': { as_of: '2026-12-08T14:30:00+00:00', count: 1, columns: [],
      data: [{ symbol: 'AAPL', days_to_earnings: 3, next_earnings_date: '2026-12-10' },
        { symbol: 'ZZZZ', days_to_earnings: 2, next_earnings_date: '2026-12-09' }] },
  };
  const t = texts(await runWidget(loadDash(answers), code));
  assert.ok(t.includes('Thursday 13:30 UTC: CPI YoY.'));
  assert.ok(t.includes('AAPL reports earnings on 2026-12-10.'));
  assert.ok(!t.some((x) => x.includes('Crude Oil')));
  assert.ok(!t.some((x) => x.includes('ZZZZ')));
  assert.ok(t.indexOf('Thursday 13:30 UTC: CPI YoY.') < t.indexOf('AAPL reports earnings on 2026-12-10.'));
});

test('16: a stock that did not trade at the other stocks\' last bar says nothing', async () => {
  const answers = {
    ...quiet,
    '/api/data/alpha_universe/rows': tableOf([{ time: '2026-12-07', aapl: 1, msft: 1 }]),
    '/api/data/alpha_things/rows': tableOf([
      { time: '2026-12-03', aapl: 16, msft: 0 },
      { time: '2026-12-04', aapl: null, msft: 4 },
    ]),
  };
  const t = texts(await runWidget(loadDash(answers), code));
  assert.ok(!t.some((x) => x.startsWith('AAPL')));
  assert.ok(t.includes('MSFT: volatility state went up.'));
});

test('16b: a stock\'s Friday bar still speaks on a weekend that only crypto has rows for', async () => {
  const answers = {
    ...quiet,
    '/api/data/alpha_things/rows': tableOf([
      { time: '2026-12-04', aapl: 16, btc_usd: 0 },
      { time: '2026-12-05', aapl: null, btc_usd: 0 },
      { time: '2026-12-06', aapl: null, btc_usd: 64 },
    ]),
  };
  const t = texts(await runWidget(loadDash(answers), code));
  assert.ok(t.includes('AAPL: opened above the last close by more than one average day\'s range.'));
  assert.ok(t.includes('BTC/USD: the combined trend forecast turned up.'));
  assert.ok(!t.some((x) => x.includes('Last completed bar')));
});

test('17: with no tables and an empty week it says how to start and that nothing is new', async () => {
  const answers = {
    '/api/data': [],
    '/api/data/alpha_things/rows': NONE,
    '/api/data/alpha_data_check/rows': NONE,
    '/api/data/alpha_universe/rows': NONE,
    '/api/data/alpha_short_history/rows': NONE,
    '/api/economic-calendar': [],
    '/api/screener': emptyScreener,
  };
  const r = await runWidget(loadDash(answers), code);
  assert.equal(r.error, null);
  const t = texts(r);
  assert.equal(t[0], 'Nothing to know yet. The daily scan makes it. To start one now: ALPHA, System, Scan now.');
  assert.ok(t.includes('Nothing new at the last bar.'));
});

const SHORT = 16;
const shortAnswers = (counts) => ({
  ...quiet,
  '/api/data/alpha_things/rows': tableOf([{ time: '2026-12-07', aapl: 0 }]),
  '/api/data/alpha_data_check/rows': tableOf([{ time: '2026-12-07', ant: SHORT + 1, bee: SHORT }]),
  '/api/data/alpha_short_history/rows': counts,
});

test('18: a market with too few bars says how many it has and needs; one without a count keeps the old sentence', async () => {
  const r = await runWidget(loadDash(shortAnswers(tableOf([{ time: '2026-12-07', ant: 120, needed: 300 }]))), code);
  assert.equal(r.error, null);
  assert.deepEqual(texts(r), ['Data check',
    'ANT: doubled days were removed from its bars.',
    'ANT: needs 300 bars, has 120.',
    'BEE: fewer than 300 completed bars, so it has no readings.']);
});

test('18b: without the table of the counts the old sentence stands', async () => {
  const r = await runWidget(loadDash(shortAnswers(NONE)), code);
  assert.equal(r.error, null);
  assert.ok(texts(r).includes('ANT: fewer than 300 completed bars, so it has no readings.'));
});

test('18c: a market with no bar at all has 0', async () => {
  const r = await runWidget(loadDash(shortAnswers(tableOf([{ time: '2026-12-07', ant: 0, needed: 300 }]))), code);
  assert.ok(texts(r).includes('ANT: needs 300 bars, has 0.'));
});

test('a failure that is not a missing table is not hidden', async () => {
  const broken = { ...quiet, '/api/data/alpha_things/rows': { __error: 'the disk is gone' } };
  assert.equal((await runWidget(loadDash(broken), code)).error, 'the disk is gone');
});

// A week with a finding, an event and a report, so a case can take one source away.
const FINDING = 'BTC/USD: the combined trend forecast turned up.';
const EVENTS = ['Thursday 13:30 UTC: CPI YoY.', 'Saturday 19:00 UTC: FOMC Minutes.'];
const EARNINGS = 'AAPL reports earnings on 2026-12-10.';
const NO_EVENTS = "This week's events could not be read: Enter your key for the calendar.";
const NO_EARNINGS = 'Earnings dates could not be read: Enter your key for the screener.';
const full = { ...shared, '/api/data/alpha_things/rows': tableOf([{ time: '2026-12-07', btc_usd: 64 }]) };
const noCalendar = { '/api/economic-calendar': { __error: 'Enter your key for the calendar.' } };
const noScreener = { '/api/screener': { __error: 'Enter your key for the screener.' } };

test('19: a source that fails leaves one dim line in its place, and the rest is drawn', async () => {
  const cases = [
    [{}, [FINDING, ...EVENTS, EARNINGS]],
    [noCalendar, [FINDING, NO_EVENTS, EARNINGS]],
    [noScreener, [FINDING, ...EVENTS, NO_EARNINGS]],
    [{ ...noCalendar, ...noScreener }, [FINDING, NO_EVENTS, NO_EARNINGS]],
  ];
  for (const [over, expected] of cases) {
    const r = await runWidget(loadDash({ ...full, ...over }), code);
    assert.equal(r.error, null);
    assert.deepEqual(texts(r), expected);
    for (const d of r.draws.filter((x) => String(x.args[0]).includes('could not be read'))) {
      assert.deepEqual({ ...d.args[1] }, { dim: true, small: true });
    }
  }
});

test('19b: with nothing found, a source that failed is never called "nothing new"', async () => {
  const calm = { ...quiet, '/api/data/alpha_things/rows': tableOf([{ time: '2026-12-07', aapl: 0 }]) };
  assert.deepEqual(texts(await runWidget(loadDash(calm), code)), ['Nothing new at the last bar.']);
  assert.deepEqual(texts(await runWidget(loadDash({ ...calm, ...noCalendar }), code)), [NO_EVENTS]);
  assert.deepEqual(texts(await runWidget(loadDash({ ...calm, ...noScreener }), code)), [NO_EARNINGS]);
});
