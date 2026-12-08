/*__ALPHA_COMMON__*/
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
