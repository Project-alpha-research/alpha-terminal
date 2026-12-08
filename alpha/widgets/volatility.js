/*__ALPHA_COMMON__*/
// Home volatility: each market's realised volatility now, as a percentile of its own last 3 years.
// The maths is done by the scan; this widget only draws the tables it wrote.
const volPct = await alphaTable(lse, "alpha_vol_pct");
if (!volPct) {
  ui.text("No volatility table yet. Run: alpha-terminal scan", { dim: true });
  return;
}
const volAnn = await alphaTable(lse, "alpha_vol_ann");
const volState = await alphaTable(lse, "alpha_vol_state");
const universe = await alphaTable(lse, "alpha_universe");

const names = universe ? universe.fields.map((f) => f.name).filter((n) => n !== "time") : [];
const markets = [];
for (const name of names) {
  const pct = alphaLatest(volPct, name);
  if (!pct) continue;
  const state = volState && alphaLatest(volState, name);
  const ann = volAnn && alphaLatest(volAnn, name);
  markets.push({
    market: name.toUpperCase(),
    cls: ALPHA_CLASSES[alphaLatest(universe, name).value] || "",
    vol: ann ? ann.value : null,
    pct: pct.value,
    code: state ? state.value : null,
    state: state ? ALPHA_VOL_WORDS[state.value] || "" : "",
    last: alphaDay(pct.time),
  });
}
markets.sort((a, b) => b.pct - a.pct);

ui.bars(markets.map((m) => {
  const bar = { label: m.market, value: m.pct };
  if (m.code === 3 || m.code === 4) bar.tone = "down";
  else if (m.code === 1) bar.tone = "up";
  return bar;
}), { decimals: 0 });
ui.table(markets, {
  columns: [
    { key: "market", label: "Market" },
    { key: "cls", label: "Class" },
    { key: "vol", label: "Volatility % a year", align: "right", decimals: 1 },
    { key: "pct", label: "Percentile", align: "right", decimals: 0 },
    { key: "state", label: "State" },
    { key: "last", label: "Last bar" },
  ],
});
ui.text(
  ALPHA_LABEL + " Realised volatility of the last 21 bars, against the same market's last 3 years. " +
    "Last completed bar " + (volPct.rows.length ? alphaDay(volPct.rows[volPct.rows.length - 1].time) : "") +
    ". Bars are UTC days.",
  { dim: true, small: true },
);
