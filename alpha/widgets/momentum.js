/*__ALPHA_COMMON__*/
// Home momentum: momentum and reversal ranks inside each asset class, and the crash flag.
// The maths is done by the scan; this widget only draws the tables it wrote.
const momRank = await alphaTable(lse, "alpha_mom_rank");
if (!momRank) {
  ui.text("No momentum table yet. Run: alpha-terminal scan", { dim: true });
  return;
}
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

const classRows = {};
for (const name of fieldNames(universe)) {
  const code = alphaLatest(universe, name).value;
  const mom = alphaLatest(momRank, name);
  if (!mom) continue;
  const rev = revRank && alphaLatest(revRank, name);
  (classRows[code] = classRows[code] || []).push({
    market: name.toUpperCase(),
    momentum: mom.value,
    reversal: rev ? rev.value : null,
    last: alphaDay(mom.time),
  });
}
for (const code of Object.keys(ALPHA_CLASSES)) {
  const rows = classRows[code];
  if (!rows) continue;
  rows.sort((a, b) => b.momentum - a.momentum);
  ui.text(ALPHA_CLASSES[code], { small: true });
  ui.table(rows, {
    columns: [
      { key: "market", label: "Market" },
      { key: "momentum", label: "Momentum rank", align: "right", decimals: 0 },
      { key: "reversal", label: "Reversal rank", align: "right", decimals: 0 },
      { key: "last", label: "Last bar" },
    ],
  });
}
ui.text(
  ALPHA_LABEL + " Ranks run from 0 to 100 inside each class. Momentum is the 12-month return " +
    "without the last month; reversal is minus the last month; both divided by 3-month volatility. " +
    "Crash flag: 24-month return below zero and volatility in the top fifth of its last 3 years. " +
    "Last completed bar " + (momRank.rows.length ? alphaDay(momRank.rows[momRank.rows.length - 1].time) : "") + ". Bars are UTC days.",
  { dim: true, small: true },
);
