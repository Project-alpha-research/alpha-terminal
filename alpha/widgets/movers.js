/*__ALPHA_VARS__*/
/*__ALPHA_COMMON__*/
// Home movers: the screener's own numbers, for US-listed stocks and ETFs above a stated floor.
// One file serves four widgets (Gainers, Losers, Gaps, Highs): each draws the section that
// ALPHA_VARS.section names, so a widget holds one table, which their layout needs to give it height.
// Nothing is calculated. The floor is a display filter here, not Python: the list redraws every
// 60 s from the page's screener snapshot, and their widget contract has no setting for it.
// The screener has no currency field; London prices are in pence. US listings are in dollars.
const US_EXCHANGES = ["NASDAQ", "NYSE", "AMEX", "CBOE"];
const MIN_PRICE = 5;                 // under $5 is a penny stock (the SEC's line), with wide spreads
const MIN_TRADED_VALUE = 10000000;   // price × 20-day average volume: $10m a day
const READ = 1000;                   // rows read per section; the page shares one snapshot
const ROWS = 8;
const GAP_MIN = 3;
const REL_VOLUME_MIN = 2;
const HIGH_WITHIN = 1;

const inScope = (r) => (r.asset_class === "stock" || r.asset_class === "etf") && US_EXCHANGES.includes(r.exchange);
// A null price or volume makes the product null or NaN, and the comparison false: under the floor.
const aboveFloor = (r) => r.price >= MIN_PRICE && r.price * r.avg_volume_20d >= MIN_TRADED_VALUE;
const up = (v) => (v > 0 ? "up" : v < 0 ? "down" : null);
const priceFmt = (v) => alphaNum(v, "price");
const pctFmt = (v) => alphaNum(v, "pct");
const SYMBOL = { key: "symbol", label: "Symbol" };
const PRICE = { key: "price", label: "Price", format: priceFmt };
const CHANGE = { key: "change", label: "24h %", format: pctFmt, tone: up };
const GAP = { key: "gap", label: "Gap %", format: pctFmt };
const SIMPLE = [SYMBOL, PRICE, CHANGE, GAP];
const sections = {
  gainers: { sort: "change_24h_pct", desc: true, keep: () => true, columns: SIMPLE },
  losers: { sort: "change_24h_pct", desc: false, keep: () => true, columns: SIMPLE },
  gaps: { sort: "rel_volume", desc: true,
    keep: (r) => Math.abs(r.gap_pct) >= GAP_MIN && r.rel_volume >= REL_VOLUME_MIN,
    columns: [SYMBOL, PRICE, GAP, CHANGE,
      { key: "rel", label: "Vol ÷ 20d avg", format: (v) => alphaNum(v, "times") }] },
  highs: { sort: "week52_high_dist_pct", desc: true,
    keep: (r) => r.week52_high_dist_pct >= -HIGH_WITHIN, columns: SIMPLE },
};
const s = Object.prototype.hasOwnProperty.call(sections, ALPHA_VARS.section) ? sections[ALPHA_VARS.section] : null;
if (!s) {
  ui.text("This widget has no section named " + ALPHA_VARS.section + ".", { dim: true, small: true });
  return;
}
const answer = await alphaScreener({ sort: s.sort, desc: s.desc, limit: READ });
const shown = [];
let hidden = 0;
for (const r of answer.data) {
  if (shown.length >= ROWS) break;
  if (!inScope(r) || !s.keep(r)) continue;
  if (aboveFloor(r)) shown.push(r); else hidden += 1;
}
if (!shown.length) {
  ui.text("None now.", { dim: true, small: true });
} else {
  ui.table(
    shown.map((r) => ({ symbol: r.symbol, price: r.price, change: r.change_24h_pct, gap: r.gap_pct, rel: r.rel_volume })),
    { columns: s.columns },
  );
}
if (hidden > 0) {
  ui.text(
    "The floor hid " + alphaNum(hidden, "count") + (hidden === 1 ? " name" : " names") +
      " ranked above the last one shown.",
    { dim: true, small: true },
  );
}
if (ALPHA_VARS.section === "gaps") {
  ui.text(
    "Vol ÷ 20d avg is today's volume so far (UTC day) over the 20-day average, so it is low until the US session trades.",
    { dim: true, small: true },
  );
}
ui.text(
  "US stocks and ETFs, " + alphaNum(MIN_PRICE, "money") + " or more, " + alphaNum(MIN_TRADED_VALUE, "money") +
    " or more a day. LSE screener, " + alphaDay(answer.as_of) + " " + answer.as_of.slice(11, 16) + " UTC.",
  { dim: true, small: true },
);
