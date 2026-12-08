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
const tables = (await lse.mydata.list())
  .filter((d) => String(d.name).startsWith("alpha_"))
  .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
if (!tables.length) {
  ui.text("No Home tables yet. Run: alpha-terminal scan", { dim: true });
  return;
}
ui.table(
  tables.map((d) => ({ table: d.name, rows: d.rows, last: alphaDay(d.last) })),
  {
    columns: [
      { key: "table", label: "Table" },
      { key: "rows", label: "Rows" },
      { key: "last", label: "Last UTC day" },
    ],
  },
);
ui.text(ALPHA_LABEL + " Bars are UTC days.", { dim: true, small: true });
