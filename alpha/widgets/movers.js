/*__ALPHA_COMMON__*/
// Home movers: the screener's own numbers, filtered to liquid stocks and ETFs. Nothing is calculated.
const MIN_AVG_VOLUME = 1000000;
const ROWS = 8;
const GAP_MIN = 3;
const REL_VOLUME_MIN = 2;
const HIGH_WITHIN = 1;

const liquid = (r) =>
  (r.asset_class === "stock" || r.asset_class === "etf") && r.avg_volume_20d >= MIN_AVG_VOLUME;
const sections = [
  { name: "Gainers", sort: "change_24h_pct", desc: true, keep: () => true },
  { name: "Losers", sort: "change_24h_pct", desc: false, keep: () => true },
  { name: "Gaps with volume", sort: "rel_volume", desc: true,
    keep: (r) => Math.abs(r.gap_pct) >= GAP_MIN && r.rel_volume >= REL_VOLUME_MIN },
  { name: "Near 52-week high", sort: "week52_high_dist_pct", desc: true,
    keep: (r) => r.week52_high_dist_pct >= -HIGH_WITHIN },
];
let asOf = "";
for (const s of sections) {
  const answer = await alphaScreener({ sort: s.sort, desc: s.desc, limit: 400 });
  asOf = answer.as_of;
  const rows = answer.data.filter((r) => liquid(r) && s.keep(r)).slice(0, ROWS);
  ui.text(s.name, { small: true });
  if (!rows.length) {
    ui.text("None now.", { dim: true, small: true });
    continue;
  }
  ui.table(
    rows.map((r) => ({ symbol: r.symbol, price: r.price, change: r.change_24h_pct, gap: r.gap_pct, rel: r.rel_volume })),
    {
      columns: [
        { key: "symbol", label: "Symbol" },
        { key: "price", label: "Price" },
        { key: "change", label: "24h %", tone: (v) => (v > 0 ? "up" : v < 0 ? "down" : null) },
        { key: "gap", label: "Gap %" },
        { key: "rel", label: "Rel vol" },
      ],
    },
  );
}
ui.text(
  ALPHA_LABEL + " LSE screener, as of " + alphaDay(asOf) + " " + asOf.slice(11, 16) +
    " UTC. 24h change, not a session change.",
  { dim: true, small: true },
);
