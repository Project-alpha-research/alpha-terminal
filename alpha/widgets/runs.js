/*__ALPHA_COMMON__*/
// Home research runs: the latest runs of the run ledger, with the readings that matter.
// The scan and the engine write the table; this widget only picks and formats its fields. A run's
// number is the `run` column (its date is a key, not a time), and its market is the name of the
// `m_` column that holds 1.
const runs = await alphaTable(lse, "alpha_runs");
if (!runs) {
  ui.text("No research runs yet. Run a backtest in the IDE, or ask the assistant to test an idea.", { dim: true });
  return;
}
const NONE = "–";
// Frozen: this list never grows, and its numbers stay. A kind without a number is named by its
// `k_` column that holds 1: `k_rank_account` is "Rank account".
const KINDS = {
  1: "Backtest", 2: "Monte Carlo", 3: "Walk-forward", 4: "Setup Lab", 5: "Many markets at once", 6: "Setup scan",
  7: "Harder look", 8: "When it works", 9: "Setup on many markets", 10: "Closer look",
  11: "Setup trade", 12: "Setup beside comparisons", 13: "Event days",
  14: "Rule taken apart", 15: "Eye test", 16: "Candle table",
};
// The printed text calls these kinds the same (`KIND_WORDS`); their columns alone would say
// "Unusual", "Mine shapes" and "Grow".
const COLUMN_WORDS = {
  k_unusual: "Unusual now", k_mine_shapes: "Mined shapes", k_grow: "Savings plan",
};
const kindOf = (r) => {
  if (KINDS[r.kind]) return KINDS[r.kind];
  const column = Object.keys(r).find((k) => k.startsWith("k_") && r[k] === 1) || "";
  if (COLUMN_WORDS[column]) return COLUMN_WORDS[column];
  const words = column.slice(2).replaceAll("_", " ");
  return words ? words[0].toUpperCase() + words.slice(1) : NONE;
};
const has = (v) => typeof v === "number" && Number.isFinite(v);
const fixed = (v, digits) => (has(v) ? v.toFixed(digits) : "");
// 20221231 as "2022-12-31", taken from the digits.
const dayOf = (v) => {
  if (!has(v)) return "";
  const s = String(Math.round(v));
  return s.slice(0, 4) + "-" + s.slice(4, 6) + "-" + s.slice(6, 8);
};

// The table holds numbers only: -1 is a run that was not checked, 0 a check that found nothing.
const lookaheadOf = (v) => {
  if (!has(v)) return "";
  if (v < 0) return "not checked";
  return v > 0 ? "suspected" : "none";
};

const rows = runs.rows.slice(-20).reverse().map((r) => {
  // A failed run has no readings; the table cannot dim a row, so each reading says so.
  const failed = r.error === 1;
  const reading = (text) => (failed ? NONE : text || NONE);
  const market = Object.keys(r).find((k) => k.startsWith("m_") && r[k] === 1);
  const from = dayOf(r.bars_from);
  const to = dayOf(r.bars_to);
  const costs = r.costs_on === 0 ? "off" : has(r.cost_pct) ? fixed(r.cost_pct, 2) + "% a side" : "";
  return {
    run: r.run,
    kind: kindOf(r),
    market: market ? alphaMarket(market.slice(2)) : NONE,
    bars: from && to ? from + " to " + to : NONE,
    sharpe: failed ? "failed" : fixed(r.sharpe, 2) || NONE,
    deflated: reading(has(r.dsr) ? fixed(r.dsr * 100, 0) + "%" : ""),
    trials: reading(has(r.trials) ? String(Math.round(r.trials)) : ""),
    costs: reading(costs),
    lookahead: reading(lookaheadOf(r.lookahead)),
    earlier: reading(fixed(r.earlier_sharpe, 2)),
    recent: reading(fixed(r.recent_sharpe, 2)),
  };
});

// A narrow box shows the left columns first, so what a run is and how honest it is lead.
alphaRows(ui, rows, {
  columns: alphaColumns(rows, [
    { key: "run", label: "Run" },
    { key: "market", label: "Market" },
    { key: "kind", label: "Kind" },
    { key: "sharpe", label: "Sharpe" },
    { key: "lookahead", label: "Look-ahead", tone: (v) => (v === "suspected" ? "down" : null) },
    { key: "costs", label: "Costs" },
    { key: "deflated", label: "Deflated" },
    { key: "trials", label: "Trials" },
    { key: "earlier", label: "Earlier" },
    { key: "recent", label: "Recent" },
    { key: "bars", label: "Bars" },
  ]),
}, "No research runs yet. Run a backtest in the IDE, or ask the assistant to test an idea.");
ui.text(
  "Readings, not verdicts. Trials counts only the tests recorded in this terminal; with more tries " +
    "Deflated would be lower. Deflated = the chance the Sharpe beats the best of that many no-skill tries.",
  { dim: true, small: true },
);
