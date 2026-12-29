/*__ALPHA_COMMON__*/
// Home matches today: the saved setups whose rule is true on the newest completed bar.
// The scan ran each rule once and wrote the table in the order it is drawn (home/matches_table.py); this
// widget only picks and words its fields. The library keeps numbers only, so a setup's name is the
// name of the `n_<number>_` column that holds 1, and its market that of the `m_` one.
const table = await alphaTable(lse, "alpha_matches");
const rows = table ? table.rows : [];
const looked = rows.length ? rows[0].ideas : 0;
const days = rows.map((r) => r.bar_day).filter((v) => v != null);
// A version of the common text without the age of the data can stand beside this file.
if (days.length && typeof alphaAge === "function") alphaAge(ui, Math.max(...days));

const marked = (r, lead) => Object.keys(r).find((k) => k.startsWith(lead) && r[k] === 1) || "";
const nameOf = (r) => {
  // The library keeps a to z, 0 to 9 and _ of a name; one with none of these still has its number.
  const name = marked(r, "n_").replace(/^n_(\d+)$/, "n_$1_idea_$1").replace(/^n_\d+_/, "").replace(/_+/g, " ");
  return name.slice(0, 1).toUpperCase() + name.slice(1);
};
const found = rows.filter((r) => r.matches === 1);
for (const r of found) {
  ui.text(nameOf(r) + " on " + alphaMarket(marked(r, "m_").slice(2)) + ", bar of " + alphaDay(r.bar_day) +
    (r.stale === 1 ? ", old bar" : ""));
}
const failed = rows.filter((r) => r.matches === -1).length;
const count = looked + " looked at" + (failed ? ", " + failed + " could not be read" : "") +
  (rows.length && rows[0].left_out ? ", " + rows[0].left_out + " not looked at" : "");
if (!table) {
  ui.text("No matches table yet. " + ALPHA_START_SCAN, { dim: true });
} else if (!looked) {
  ui.text("No saved setups yet. Ask the assistant: save this setup as <name>.", { dim: true });
} else if (!found.length) {
  ui.text("No saved setup matches on the newest bar (" + count + ").");
} else {
  ui.text(count + ".", { dim: true, small: true });
}
ui.text("A match is not a reason to buy.", { small: true });
