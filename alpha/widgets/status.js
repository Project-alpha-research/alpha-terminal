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
// "Last UTC day" would be a date in 2000. alpha_follows and alpha_matches are left out for the same reason.
// alpha_bars_library and alpha_repeat are left out: each has its own line below.
// alpha_short_history is left out: "Things to know" says what it holds.
const NOT_LISTED = ["alpha_runs", "alpha_follows", "alpha_matches", "alpha_bars_library", "alpha_repeat",
  "alpha_short_history"];
const tables = (await lse.mydata.list())
  .filter((d) => String(d.name).startsWith("alpha_"))
  .filter((d) => !NOT_LISTED.includes(d.name))
  .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
const listed = tables.map((d) => ({ table: d.title, rows: d.rows, last: alphaDay(d.last) }));
alphaRows(ui, listed, {
  columns: alphaColumns(listed, [
    { key: "table", label: "Table" },
    { key: "rows", label: "Rows" },
    { key: "last", label: "Last UTC day" },
  ]),
}, "No Home tables yet. " + ALPHA_START_SCAN);
if (!listed.length) return;
// The page's two lines live here, the last widget on the board. The date is the last completed UTC
// day the scan stamped on alpha_universe: alpha_engine is stamped with today, whose bar is still forming.
const universe = tables.find((d) => d.name === "alpha_universe");
const library = await alphaTable(lse, "alpha_bars_library");
const held = library && library.rows.at(-1);
if (held) {
  const count = alphaNum(held.markets, "count");
  ui.text("Bars library: " + count + " markets without the small stocks, to " + alphaDay(held.time), { dim: true, small: true });
}
// The scan repeats one recorded test a night (home/repeat.py); its `figure` code is a place in this list.
const FIGURES = ["Sharpe", "net profit", "trades", "largest drawdown %", "profit factor"];
const repeated = await alphaTable(lse, "alpha_repeat");
const check = repeated && repeated.rows.at(-1);
if (check) {
  const figures = (row) => {
    const shown = (v) => (v == null ? "not defined" : v.toFixed(row.digits));
    return " (" + FIGURES[row.figure - 1] + " " + shown(row.now) + ", stored " + shown(row.stored) + ").";
  };
  // Their text takes no colour, so it is set on the element; "down" is their one warning colour.
  const warn = (words) => { ui.text(words, { small: true }).style.color = ui.theme.down; };
  const said = "Repeat check: run " + check.run;
  if (check.same === 1) {
    ui.text(said + " gave the same figures", { dim: true, small: true });
  } else if (check.same === 0) {
    const reason = check.version === check.stored_version
      ? "The data or the engine changed."
      : "The engine changed from version " + check.stored_version + " to " + check.version + ".";
    warn(said + " gave other figures" + figures(check) + " " + reason);
  } else {
    // The name of the `x_` column that holds 1 is the reason; an older table has no such column.
    const reason = Object.keys(check).find((k) => k.startsWith("x_") && check[k] === 1);
    ui.text(said + " could not be repeated." + (reason ? " " + alphaFromHex(reason.slice(2)) : ""), { small: true });
  }
  // The rows before the newest: runs that gave other figures at their own last repeat.
  for (const row of repeated.rows.slice(0, -1)) warn("Still different: run " + row.run + figures(row));
  if (check.more > 0) warn(check.more + " more.");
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
