/*__ALPHA_COMMON__*/
// Home momentum: momentum and reversal ranks inside each asset class, and the crash flag.
// The maths is done by the scan; this widget only draws the tables it wrote.
const momRank = await alphaTable(lse, "alpha_mom_rank");
if (!momRank) {
  ui.text("No momentum table yet. Run: alpha-terminal scan", { dim: true });
  return;
}
alphaAge(ui, momRank.rows.at(-1)?.time);
const revRank = await alphaTable(lse, "alpha_rev_rank");
const crash = await alphaTable(lse, "alpha_crash");
const universe = await alphaTable(lse, "alpha_universe");

const fieldNames = (table) => (table ? table.fields.map((f) => f.name).filter((n) => n !== "time") : []);
const flagged = fieldNames(crash).filter((name) => {
  const latest = alphaLatest(crash, name);
  return latest && latest.value === 1;
});
if (!flagged.length) {
  ui.text("Crash flag: off in every market.", { small: true });
} else {
  ui.number(flagged.length, { label: "Markets with crash flag on", tone: "down" });
  ui.text("Crash flag on: " + flagged.map((n) => n.toUpperCase()).join(", "), { small: true });
}

// One table for the page's box: a widget draws at most one, or their layout shrinks each to nothing.
const CLASS_ORDER = ["Stock", "ETF", "Crypto"];
const classRank = (word) => (CLASS_ORDER.includes(word) ? CLASS_ORDER.indexOf(word) : CLASS_ORDER.length);
const rows = [];
for (const name of fieldNames(universe)) {
  const code = alphaLatest(universe, name).value;
  const mom = alphaLatest(momRank, name);
  if (!mom) continue;
  const rev = revRank && alphaLatest(revRank, name);
  rows.push({
    market: name.toUpperCase(),
    cls: ALPHA_CLASSES[code] || "Class " + code,
    momentum: mom.value,
    reversal: rev ? rev.value : null,
    last: alphaDay(mom.time),
  });
}
rows.sort((a, b) =>
  classRank(a.cls) - classRank(b.cls) || (a.cls < b.cls ? -1 : a.cls > b.cls ? 1 : 0) || b.momentum - a.momentum);
alphaRows(ui, rows, {
  columns: alphaColumns(rows, [
    { key: "market", label: "Market" },
    { key: "cls", label: "Class" },
    { key: "momentum", label: "Momentum rank", align: "right", decimals: 0 },
    { key: "reversal", label: "Reversal rank", align: "right", decimals: 0 },
    { key: "last", label: "Last bar" },
  ]),
}, "No market has a momentum rank yet.");
ui.text(
  "Ranks run from 0 to 100 inside each class. Momentum is the 12-month return " +
    "without the last month; reversal is minus the last month; both divided by 3-month volatility. " +
    "Crash flag: 24-month return below zero and volatility in the top fifth of its last 3 years.",
  { dim: true, small: true },
);
