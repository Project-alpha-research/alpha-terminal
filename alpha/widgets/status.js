/*__ALPHA_COMMON__*/
// The launcher writes `alpha_engine` at start. A missing table, or a failed read, draws nothing:
// the widget must never fail because of its own warning.
try {
  const [engine] = (await lse.mydata.rows("alpha_engine")).rows.slice(-1);
  if (engine && (Number(engine.engine_ours) === 0 || Number(engine.plugin_errors) > 0)) {
    ui.text(
      "Honest engine is OFF: " + Number(engine.plugin_errors) + " plug-in errors, or LSE's own " +
        "engine is active. The numbers on the backtest screen are LSE's own. " +
        "Details: /api/alpha/health.",
    );
  }
} catch (e) {
  // No alpha_engine table yet, or the terminal did not answer: nothing extra to draw.
}
// Home tables: our tables (alpha_*) and the last UTC day each one holds.
// alpha_runs is left out: its rows are keyed by run number written as a day in 2000, so its
// "Last UTC day" would be a date in 2000. alpha_bars_library is left out: it has its own line below.
const tables = (await lse.mydata.list())
  .filter((d) => String(d.name).startsWith("alpha_"))
  .filter((d) => d.name !== "alpha_runs" && d.name !== "alpha_bars_library")
  .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
if (!tables.length) {
  ui.text("No Home tables yet. Run: alpha-terminal scan", { dim: true });
  return;
}
const listed = tables.map((d) => ({ table: d.name, rows: d.rows, last: alphaDay(d.last) }));
ui.table(listed, {
  columns: alphaColumns(listed, [
    { key: "table", label: "Table" },
    { key: "rows", label: "Rows" },
    { key: "last", label: "Last UTC day" },
  ]),
});
// The page's two lines live here, the last widget on the board. The date is the last completed UTC
// day the scan stamped on alpha_universe: alpha_engine is stamped with today, whose bar is still forming.
const universe = tables.find((d) => d.name === "alpha_universe");
const library = await alphaTable(lse, "alpha_bars_library");
const held = library && library.rows.at(-1);
if (held) {
  const count = alphaNum(held.markets, "count");
  ui.text("Bars library: " + count + " markets, to " + alphaDay(held.time), { dim: true, small: true });
}
ui.text(ALPHA_NO_EDGE, { small: true });
ui.text(alphaFooter(universe ? alphaDay(universe.last) : ""), { dim: true, small: true });
// The movers' long explanation, said once for the page here, not on each of the four widgets.
ui.text(
  "Movers: the screener gives no currency, and London prices are in pence, so only US-listed stocks and ETFs " +
    "(NASDAQ, NYSE, AMEX, CBOE) are shown. 24h change is not a session change. A name with no price or volume " +
    "is under the floor. To see every name, open MARKETS > SCREENER and sort by 24h %, Rel vol or 52w high %.",
  { dim: true, small: true },
);
