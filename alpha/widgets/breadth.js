/*__ALPHA_COMMON__*/
// Home market breadth: how many stocks of the bars library take part, each figure with its place
// in its own past. The maths is done by the scan; this widget only draws the table it wrote.
const breadth = await alphaTable(lse, "alpha_breadth");
if (!breadth) {
  ui.text("No breadth table yet. Run: alpha-terminal scan", { dim: true });
  return;
}
alphaAge(ui, breadth.rows.at(-1)?.time);
const FIGURES = [
  ["above_50", "Above the 50-day average"],
  ["above_200", "Above the 200-day average"],
  ["highs_less_lows", "New highs less new lows"],
];
const drawn = FIGURES.map(([name, label]) => ({ name, label, now: alphaLatest(breadth, name) })).filter((f) => f.now);
if (!drawn.length) {
  ui.text("Too few stocks in the bars library for a breadth.", { dim: true, small: true });
} else {
  ui.row(() => {
    for (const f of drawn) {
      const place = alphaLatest(breadth, f.name + "_place");
      ui.number(f.now.value, {
        label: f.label, suffix: "%", decimals: 0,
        sub: place ? "higher than " + alphaNum(place.value, "count") + "% of its past days" : "no place in its past yet",
      });
    }
  });
  const recent = breadth.rows.slice(-250);
  const series = (name) => recent.filter((r) => r[name] != null).map((r) => ({ t: r.time, v: r[name] }));
  ui.line([
    { name: "above 50-day", data: series("above_50") },
    { name: "above 200-day", data: series("above_200") },
  ], { min: 0, max: 100, decimals: 0 });
}
const counted = alphaLatest(breadth, "counted_50");
ui.text(
  alphaNum(counted ? counted.value : 0, "count") + " stocks of the library, survivors only, UTC days. " + __ALPHA_LOSERS__,
  { dim: true, small: true },
);
