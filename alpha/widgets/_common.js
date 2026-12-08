// Shared by every Home widget; the board builder puts this text where a widget has the common token.
// Why: one label and one date rule, so no widget words a reading differently from another.
const ALPHA_LABEL = "Reading; no tested edge; today's list (survivors only).";

// `t` is epoch seconds or a "YYYY-MM-DD hh:mm:ss" string; the answer is the UTC day, or "".
function alphaDay(t) {
  if (t == null) return "";
  if (typeof t === "number") return new Date(t * 1000).toISOString().slice(0, 10);
  return String(t).slice(0, 10);
}
