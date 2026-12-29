/*__ALPHA_COMMON__*/
// Home followed ideas: what each idea did on paper since it is followed, beside its own backtest.
// The scan writes the table in the order to draw; this widget only words its fields. An idea's date
// is a key, not a time. Its name is in the `x_<number>_` column that holds 1, its market the `m_` one.
const follows = await alphaTable(lse, "alpha_follows");
const ideas = follows ? follows.rows.filter((r) => r.following === 1) : [];
const NONE = "–";
const POSITIONS = { "1": "long", "-1": "short", "0": "none" };
const has = (v) => typeof v === "number" && Number.isFinite(v);
const pct = (v) => (v > 0 ? "+" : "") + v.toFixed(2) + "%";
// 20261207 as "2026-12-07", taken from the digits.
const dayOf = (v) => String(v).replace(/^(\d{4})(\d{2})(\d{2})$/, "$1-$2-$3");
const marked = (r, prefix) => Object.keys(r).find((k) => k.startsWith(prefix) && r[k] === 1) || "";

// The hex of the name's bytes. An older table has only the `n_` column: the library keeps a to z, 0 to 9 and _
// of a name there, and one with none of these still has its number.
const nameOf = (r) => {
  const hex = marked(r, "x_").replace(/^x_\d+_?/, "");
  if (hex) return new TextDecoder().decode(Uint8Array.from(hex.match(/../g), (byte) => parseInt(byte, 16)));
  const [, number, name] = /^n_(\d+)_?(.*)$/.exec(marked(r, "n_"));
  return name ? name.replace(/_+/g, " ") : "idea " + number;
};

const rows = ideas.map((r) => ({
  idea: nameOf(r),
  position: POSITIONS[r.position] || NONE,
  paper: has(r.paper_pct) ? pct(r.paper_pct) + (r.costs_on === 1 ? "" : " (not after costs)") : NONE,
  range: has(r.low_pct) && has(r.high_pct) ? pct(r.low_pct) + " to " + pct(r.high_pct) : NONE,
  days: String(r.days),
  market: alphaMarket(marked(r, "m_").slice(2)) || NONE,
  last: has(r.last) ? dayOf(r.last) : NONE,
}));
// A phone shows the left columns first and scrolls to the others, so the idea and its position lead.
alphaRows(ui, rows, {
  columns: alphaColumns(rows, [
    { key: "idea", label: "Idea" },
    { key: "position", label: "Position now" },
    { key: "paper", label: "Paper, after costs" },
    { key: "range", label: "Usual in the backtest" },
    { key: "days", label: "Days followed" },
    { key: "market", label: "Market" },
    { key: "last", label: "Last update" },
  ]),
}, "No followed ideas yet. Ask the assistant: follow my idea <name>.");
if (!rows.length) return;
ui.text("Paper only. No order is sent.", { small: true });
ui.text("Usual in the backtest = the 5th to 95th percentile of its own return over as many days as the idea is followed.", { dim: true, small: true });
