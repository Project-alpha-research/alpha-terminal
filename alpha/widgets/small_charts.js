/*__ALPHA_COMMON__*/
// Home small charts: fifteen markets on one scale, so a flat line means a quiet market.
// The maths is done by the scan; this widget only draws the table it wrote.
const changes = await alphaTable(lse, "alpha_small_charts");
if (!changes) {
  ui.text("No small charts yet. Run: alpha-terminal scan", { dim: true });
  return;
}
alphaAge(ui, changes.rows.at(-1)?.time);
const names = changes.fields.map((f) => f.name).filter((name) => name !== "time" && alphaLatest(changes, name));
const values = names.flatMap((name) => changes.rows.map((r) => r[name]).filter((v) => v != null));
const min = Math.min(...values), max = Math.max(...values);
const percent = (v) => alphaNum(v, "pct") + "%";
// Their chart writes the names of its lines only when it has two; the second one marks no change.
const zero = changes.rows.map((r) => ({ t: r.time, v: 0 }));
const PER_ROW = 5;
for (let i = 0; i < names.length; i += PER_ROW) {
  ui.row(() => {
    for (const name of names.slice(i, i + PER_ROW)) {
      const data = changes.rows.filter((r) => r[name] != null).map((r) => ({ t: r.time, v: r[name] }));
      const title = name.toUpperCase() + " " + percent(alphaLatest(changes, name).value);
      ui.line([{ name: title, data }, { name: "0", data: zero }], { min, max });
    }
  });
}
ui.text(
  "Change over 60 trading days in percent. Every chart has the scale " + percent(min) + " to " + percent(max) + ".",
  { dim: true, small: true },
);
