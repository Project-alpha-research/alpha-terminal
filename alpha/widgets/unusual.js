/*__ALPHA_COMMON__*/
// Home unusual now: the markets whose last 20 bars are shaped least like their own past.
// The scan works the numbers out in the lab; this widget only sorts and draws the tables it wrote.
const percentile = await alphaTable(lse, "alpha_unusual_pct");
if (!percentile) {
  ui.text("No table of unusual shapes yet. It needs the lab, a separate set of packages. " + ALPHA_START_SCAN, { dim: true });
  return;
}
const SHOWN = 10;
const likeness = await alphaTable(lse, "alpha_unusual_like");
const rows = [];
for (const name of percentile.fields.map((f) => f.name).filter((n) => n !== "time")) {
  const score = alphaLatest(percentile, name);
  if (!score) continue;
  const alike = likeness && alphaLatest(likeness, name);
  rows.push({
    market: alphaMarket(name),
    percentile: score.value,
    likeness: alike ? alike.value : null,
    last: alphaDay(score.time),
  });
}
rows.sort((a, b) =>
  b.percentile - a.percentile || a.likeness - b.likeness || (a.market < b.market ? -1 : 1));
const shown = rows.slice(0, SHOWN);
alphaRows(ui, shown, {
  columns: alphaColumns(shown, [
    { key: "market", label: "Market" },
    { key: "percentile", label: "Percentile", align: "right", decimals: 0 },
    { key: "likeness", label: "Likeness", align: "right", decimals: 2 },
    { key: "last", label: "Last bar" },
  ]),
}, "No market has enough history for this yet.");
ui.text(
  "The last 20 bars of each market against its own past, the " + SHOWN + " most unusual first. " +
    "Percentile: the share of its earlier days that looked less unusual. Likeness: how close the most " +
    "similar earlier stretch is (1.00 is the same shape). Unusual is not good or bad, and it does not " +
    "say what follows.",
  { dim: true, small: true },
);
