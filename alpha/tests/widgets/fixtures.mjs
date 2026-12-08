// Fake bodies for every path the shipped widgets read. A later widget order adds its paths here.
// Why: the answers are made up and small, so a test proves what a widget does with a shape,
// never anything about the market.
export const answers = {
  '/api/data': [
    { symbol: 'alpha_universe', name: 'alpha_universe', kind: 'series', rows: 1,
      first_ts: 1796601600, last_ts: 1796601600, folder: 'ALPHA Home' },
    { symbol: 'GOLD', name: 'GOLD', kind: 'series', rows: 1,
      first_ts: 1796601600, last_ts: 1796601600, folder: 'My files' },
  ],
};
