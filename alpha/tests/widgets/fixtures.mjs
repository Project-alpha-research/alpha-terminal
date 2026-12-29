// Fake bodies for every path the shipped widgets read. A later widget order adds its paths here.
// Why: the answers are made up and small, so a test proves what a widget does with a shape,
// never anything about the market.

const FIELDS = ['symbol', 'name', 'asset_class', 'price', 'change_24h_pct', 'gap_pct', 'rel_volume',
  'avg_volume_20d', 'dollar_volume', 'week52_high_dist_pct', 'latest_headline', 'news_count_24h',
  'next_earnings_date', 'days_to_earnings', 'exchange', 'latest_headline_at'];

// One screener row with every field null but the ones given. Their sort drops a row whose sort
// field is null, so a row that belongs to one case leaves the other cases' sort fields null.
export function screenerRow(symbol, asset_class, fields = {}) {
  const row = {};
  for (const f of FIELDS) row[f] = null;
  return { ...row, symbol, name: symbol, asset_class, price: 10, ...fields };
}

export function screenerAnswer(rows) {
  return { as_of: '2026-12-08T14:30:00+00:00', count: rows.length, columns: FIELDS, data: rows };
}

// Price 10 by default: $20m a day is above the Movers floor.
const LIQUID = { avg_volume_20d: 2e6, exchange: 'NASDAQ' };

// Movers, gainers and losers (case 2): sorted by `change_24h_pct` only these rows count.
export const moverRows = [
  screenerRow('NVDA', 'stock', { ...LIQUID, change_24h_pct: 5.0 }),
  screenerRow('TINY', 'stock', { exchange: 'NASDAQ', avg_volume_20d: 1e3, change_24h_pct: 40.0 }),
  screenerRow('SPY', 'etf', { ...LIQUID, change_24h_pct: 1.0 }),
  screenerRow('BTC/USD', 'crypto', { change_24h_pct: 9.0, news_count_24h: 0 }),
  screenerRow('XOM', 'stock', { ...LIQUID, change_24h_pct: -4.0 }),
];

// Rows the floor hides or skips (case 20). Not in `rows`, so no other case sees them.
export const floorRows = [
  screenerRow('PENNY', 'stock', { exchange: 'NASDAQ', price: 0.5, avg_volume_20d: 5e7, change_24h_pct: 900.0 }),
  screenerRow('NOVOL', 'stock', { exchange: 'NASDAQ', price: 20, change_24h_pct: 7.0 }),
  screenerRow('ZERO', 'stock', { exchange: 'NYSE', price: 20, avg_volume_20d: 0, change_24h_pct: 6.0 }),
  screenerRow('NOPRICE', 'stock', { exchange: 'NYSE', price: null, avg_volume_20d: 5e7, change_24h_pct: 3.0 }),
  screenerRow('LONG.UK', 'stock', { price: 500, avg_volume_20d: 1e6, change_24h_pct: 8.0 }),
];

const rows = [
  ...moverRows,
  // Gaps with volume (case 3): sorted by `rel_volume` only these two count.
  screenerRow('AMD', 'stock', { ...LIQUID, gap_pct: 4.0, rel_volume: 3.0 }),
  screenerRow('INTC', 'stock', { ...LIQUID, gap_pct: 1.0, rel_volume: 5.0 }),
  // Near 52-week highs (case 4), and news and earnings (cases 6 and 10).
  screenerRow('MSFT', 'stock', { ...LIQUID, week52_high_dist_pct: -0.5, latest_headline: 'H2',
    latest_headline_at: '2026-12-08T08:00:00+00:00', news_count_24h: 3, next_earnings_date: '2026-12-09', days_to_earnings: 2 }),
  screenerRow('META', 'stock', { ...LIQUID, week52_high_dist_pct: -2.0 }),
  screenerRow('AAPL', 'stock', { latest_headline: 'H1',
    latest_headline_at: '2026-12-08T09:30:00+00:00', news_count_24h: 2,
    next_earnings_date: '2026-12-10', days_to_earnings: 3 }),
];

// A table answer with a time field and one number field per market.
export function tableOf(rows) {
  const names = Object.keys(rows[0]).filter((k) => k !== 'time');
  return {
    ok: true, nrows: rows.length, truncated: false, rows,
    fields: [{ name: 'time', type: 'date' }, ...names.map((name) => ({ name, type: 'number' }))],
  };
}

export const answers = {
  '/api/data': [
    { symbol: 'alpha_universe', name: 'alpha_universe', kind: 'series', rows: 1,
      first_ts: 1796601600, last_ts: 1796601600, folder: 'ALPHA Home' },
    { symbol: 'GOLD', name: 'GOLD', kind: 'series', rows: 1,
      first_ts: 1796601600, last_ts: 1796601600, folder: 'My files' },
  ],
  '/api/data/alpha_universe/rows': {
    ok: true, nrows: 1, truncated: false, rows: [{ time: '2026-12-07', aapl: 1, btc_usd: 3 }],
    fields: [{ name: 'time', type: 'date' }, { name: 'aapl', type: 'number' },
      { name: 'btc_usd', type: 'number' }],
  },
  // The trend tables (the trend widget). A stock has no row on the weekend; crypto does.
  '/api/data/alpha_trend/rows': {
    ok: true, nrows: 3, truncated: false,
    rows: [
      { time: '2026-12-04', aapl: 12.5, btc_usd: 1.0 },
      { time: '2026-12-05', aapl: null, btc_usd: 2.0 },
      { time: '2026-12-06', aapl: null, btc_usd: -3.0 },
    ],
    fields: [{ name: 'time', type: 'date' }, { name: 'aapl', type: 'number' },
      { name: 'btc_usd', type: 'number' }],
  },
  '/api/data/alpha_trend_breadth/rows': {
    ok: true, nrows: 3, truncated: false,
    rows: [
      { time: '2026-12-04', all: 100, stock: 100, crypto: 100 },
      { time: '2026-12-05', all: 100, stock: 100, crypto: 100 },
      { time: '2026-12-06', all: 50, stock: 100, crypto: 0 },
    ],
    fields: [{ name: 'time', type: 'date' }, { name: 'all', type: 'number' },
      { name: 'stock', type: 'number' }, { name: 'crypto', type: 'number' }],
  },
  // The breadth of the library's stocks (the breadth widget): shares in percent, and their places.
  '/api/data/alpha_breadth/rows': tableOf([
    { time: '2026-12-03', above_50: 58.4, above_200: 61, new_highs: 4, new_lows: 10, highs_less_lows: -2,
      counted_50: 300, counted_200: 290, counted_252: 280, above_50_place: 70.2, above_200_place: 55, highs_less_lows_place: 30 },
    { time: '2026-12-04', above_50: 62.4, above_200: null, new_highs: 12, new_lows: 3, highs_less_lows: 3.2,
      counted_50: 300, counted_200: 19, counted_252: 280, above_50_place: 72.3, above_200_place: null, highs_less_lows_place: 80.6 },
  ]),
  // The change since the first day in percent (the small charts widget).
  '/api/data/alpha_small_charts/rows': tableOf([
    { time: '2026-12-03', spy: 0, qqq: 0, btc_usd: 0 },
    { time: '2026-12-04', spy: 1.5, qqq: -4, btc_usd: 6.2 },
    { time: '2026-12-07', spy: 3.1, qqq: null, btc_usd: 0 },
  ]),
  // The momentum tables (the momentum widget). One crypto market is too few to rank: null.
  '/api/data/alpha_mom_rank/rows': tableOf([
    { time: '2026-12-03', aapl: 100, msft: 0, btc_usd: null },
    { time: '2026-12-04', aapl: 100, msft: 0, btc_usd: null },
  ]),
  '/api/data/alpha_rev_rank/rows': tableOf([
    { time: '2026-12-04', aapl: 0, msft: 100, btc_usd: null },
  ]),
  '/api/data/alpha_crash/rows': tableOf([
    { time: '2026-12-04', aapl: 0, msft: 1, btc_usd: 0 },
  ]),
  // The volatility tables (the volatility widget): percent a year, percentile, state code.
  '/api/data/alpha_vol_ann/rows': tableOf([
    { time: '2026-12-04', aapl: 31.2, msft: 18.0, btc_usd: 45.5 },
  ]),
  '/api/data/alpha_vol_pct/rows': tableOf([
    { time: '2026-12-04', aapl: 97, msft: 50, btc_usd: 10 },
  ]),
  '/api/data/alpha_vol_state/rows': tableOf([
    { time: '2026-12-04', aapl: 4, msft: 2, btc_usd: 1 },
  ]),
  // The unusual tables (the unusual widget): one row, each market on its own last bar.
  '/api/data/alpha_unusual_pct/rows': tableOf([
    { time: '2026-12-04', aapl: 88, msft: 40, btc_usd: null },
  ]),
  '/api/data/alpha_unusual_like/rows': tableOf([
    { time: '2026-12-04', aapl: 0.81, msft: 0.93, btc_usd: null },
  ]),
  // The things table (the things widget): one code per market, and the scan's data check.
  '/api/data/alpha_things/rows': tableOf([
    { time: '2026-12-04', aapl: 2, btc_usd: 0 },
  ]),
  '/api/data/alpha_data_check/rows': tableOf([
    { time: '2026-12-07', aapl: 0, btc_usd: 0 },
  ]),
  // The markets with too few bars, and the number a reading needs. No such market: `needed` alone.
  '/api/data/alpha_short_history/rows': tableOf([{ time: '2026-12-07', needed: 300 }]),
  // The research runs table (the runs widget): the time is a key (2000-01-01 plus the run number
  // in days), the run number is the `run` column and the market is the `m_` column that holds 1.
  '/api/data/alpha_runs/rows': tableOf([
    { time: '2000-01-02', run: 1, kind: 1, bars_from: 20200101, bars_to: 20221231, sharpe: 0.8,
      dsr: 0.41, trials: 3, costs_on: 1, cost_pct: 0.1, lookahead: 0, earlier_sharpe: 0.5,
      recent_sharpe: 1.4, m_aapl: 1, m_btc_usd: null },
    { time: '2000-01-03', run: 2, kind: 3, bars_from: 20200101, bars_to: 20221231, sharpe: 1.2,
      dsr: null, trials: null, costs_on: 0, cost_pct: null, lookahead: 2, earlier_sharpe: null,
      recent_sharpe: null, m_aapl: null, m_btc_usd: 1 },
  ]),
  // The followed ideas (the follows widget): the time is a key, the name is the `n_` column and the
  // market the `m_` column that holds 1.
  '/api/data/alpha_follows/rows': tableOf([
    { time: '2000-01-02', following: 1, days: 23, costs_on: 1, position: 1, paper_pct: 2.857,
      low_pct: -1.2, high_pct: 3.404, last: 20261207, m_btc_usd: 1, n_1_turn_of_the_month: 1,
      m_aapl: null, n_2_gap_fade: null },
    { time: '2000-01-03', following: 1, days: 4, costs_on: 1, position: 0, paper_pct: -0.5,
      low_pct: -2, high_pct: 2, last: 20261204, m_btc_usd: null, n_1_turn_of_the_month: null,
      m_aapl: 1, n_2_gap_fade: 1 },
  ]),
  // The saved setups on the newest bar (the matches widget), keyed as the follows table is.
  '/api/data/alpha_matches/rows': tableOf([
    { time: '2000-01-02', ideas: 2, matches: 1, bar_day: 1796601600, stale: 0, n_1_pullback: 1, n_2_dip: null, m_aapl: 1, m_btc_usd: null },
    { time: '2000-01-03', ideas: 2, matches: 0, bar_day: 1796601600, stale: 0, n_1_pullback: null, n_2_dip: 1, m_aapl: null, m_btc_usd: 1 },
  ]),
  // The repeat check line (the status widget). Not there until a scan repeats a run.
  '/api/data/alpha_repeat/rows': { __error: 'no dataset named alpha_repeat' },
  // The bars library line (the status widget). Not there until a scan writes it.
  '/api/data/alpha_bars_library/rows': { __error: 'no dataset named alpha_bars_library' },
  '/api/screener': screenerAnswer(rows),
  '/api/news/feed': {
    events: [
      { seendate: '20261207T080000Z', source: 'Wire A', headline: 'Early story' },
      { seendate: '20261207T114500Z', source: 'Wire B', headline: 'Late story' },
      { seendate: '20261206T230000Z', source: 'Wire C', headline: 'Old story' },
      { seendate: '20261207T114500Z', source: 'Wire D', headline: 'Same batch story' },
    ],
  },
  '/api/economic-calendar': [
    { datetime: '2026-12-10T13:30:00', event: 'CPI YoY', consensus: '3.1%', previous: '3.2%' },
    { datetime: '2026-12-11T14:00:00', event: 'Crude Oil Inventories', consensus: '1.2M', previous: '0.9M' },
    { datetime: '2026-12-12T19:00:00', event: 'FOMC Minutes', consensus: null, previous: null },
  ],
};

// The `alpha_engine` table the launcher writes at start (one row), added to the shipped answers.
export function withEngine(row) {
  return {
    ...answers,
    '/api/data': [
      ...answers['/api/data'],
      { symbol: 'alpha_engine', name: 'Honest engine', kind: 'series', rows: 1,
        first_ts: 1796688000, last_ts: 1796688000, folder: 'ALPHA Home' },
    ],
    '/api/data/alpha_engine/rows': {
      ok: true, nrows: 1, truncated: false, rows: [{ time: '2026-12-08', ...row }],
      fields: [{ name: 'time', type: 'date' }, { name: 'engine_ours', type: 'number' },
        { name: 'engine_version', type: 'number' }, { name: 'plugin_errors', type: 'number' }],
    },
  };
}
