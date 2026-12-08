/*__ALPHA_COMMON__*/
// Home trend: one combined forecast per market (-20 to +20) and the share of markets in an uptrend.
// The maths is done by the scan; this widget only draws the tables it wrote.
const trend = await alphaTable(lse, "alpha_trend");
if (!trend) {
  ui.text("No trend table yet. Run: alpha-terminal scan", { dim: true });
  return;
}
const breadth = await alphaTable(lse, "alpha_trend_breadth");
const universe = await alphaTable(lse, "alpha_universe");

const classWord = (field) =>
  Object.values(ALPHA_CLASSES).find((word) => word.toLowerCase() === field) || field;
ui.row(() => {
  ui.number(alphaLatest(breadth, "all").value, {
    label: "Share of markets in uptrend", suffix: "%", decimals: 0,
  });
  for (const f of breadth.fields.map((x) => x.name).filter((n) => n !== "time" && n !== "all")) {
    ui.number(alphaLatest(breadth, f).value, { label: classWord(f), suffix: "%", decimals: 0 });
  }
});

const names = trend.fields.map((f) => f.name).filter((name) => name !== "time");
const markets = [];
let newest = "";
for (const name of names) {
  const latest = alphaLatest(trend, name);
  if (!latest) continue;
  const code = universe && alphaLatest(universe, name);
  markets.push({
    market: name.toUpperCase(),
    cls: code ? ALPHA_CLASSES[code.value] || "" : "",
    forecast: latest.value,
    last: alphaDay(latest.time),
  });
  if (alphaDay(latest.time) > newest) newest = alphaDay(latest.time);
}
markets.sort((a, b) => b.forecast - a.forecast);
ui.table(markets, {
  columns: [
    { key: "market", label: "Market" },
    { key: "cls", label: "Class" },
    { key: "forecast", label: "Forecast", align: "right", decimals: 1,
      tone: (v) => (v > 0 ? "up" : v < 0 ? "down" : null) },
    { key: "last", label: "Last bar" },
  ],
});
ui.line(
  breadth.rows.slice(-120).filter((r) => r.all != null).map((r) => ({ t: r.time, v: r.all })),
  { decimals: 0 },
);
ui.text(
  ALPHA_LABEL + " pysystemtrade defaults, not a named trader's system. Forecasts run from -20 to +20. " +
    "Last completed bar " + newest + ". Bars are UTC days.",
  { dim: true, small: true },
);
