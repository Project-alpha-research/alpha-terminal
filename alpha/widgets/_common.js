// Shared by every Home widget; the board builder puts this text where a widget has the common token.
// Why: one label and one date rule, so no widget words a reading differently from another.
const ALPHA_LABEL = "Reading; no tested edge; today's list (survivors only).";

// The class code the alpha_universe table stores, as a word. The board builder fills the token.
const ALPHA_CLASSES = __ALPHA_CLASSES__;

// The volatility state code the alpha_vol_state table stores, as a word. The board builder fills the token.
const ALPHA_VOL_WORDS = __ALPHA_VOL_WORDS__;

// The sentence of each bit of an alpha_things code, and of each bit of an alpha_data_check code.
// The board builder fills the tokens. `{symbol}` in a sentence is put in place by alphaSentences.
const ALPHA_THINGS = __ALPHA_THINGS__;
const ALPHA_FINDINGS = __ALPHA_FINDINGS__;

// `t` is epoch seconds or a "YYYY-MM-DD hh:mm:ss" string; the answer is the UTC day, or "".
function alphaDay(t) {
  if (t == null) return "";
  if (typeof t === "number") return new Date(t * 1000).toISOString().slice(0, 10);
  return String(t).slice(0, 10);
}

// lse.screener() drops its options in this release (widget.js line 70), so ask the page
// directly, in the message shape widget.js uses. Ids start at 1e9 so they never meet its own.
let alphaSeq = 1e9;
function alphaScreener(opts) {
  return new Promise((resolve, reject) => {
    const id = ++alphaSeq;
    const onReply = (e) => {
      const d = e.data;
      if (e.source !== parent || !d || d.lse !== 1 || d.reply !== id) return;
      window.removeEventListener("message", onReply);
      if (d.ok) resolve(d.value); else reject(new Error(String(d.error || "the call failed")));
    };
    window.addEventListener("message", onReply);
    parent.postMessage({ lse: 1, call: id, method: "screener", args: opts }, "*");
  });
}

// The column name their importer stores for a symbol: the same rule as Python's `column_name`,
// so a screener symbol can be matched with a field of the alpha_universe table.
function alphaColumn(symbol) {
  return String(symbol).replace(/[^A-Za-z0-9_]+/g, "_").replace(/^_+|_+$/g, "").toLowerCase() || "value";
}

// The owner's markets as stored column names. Empty until the first scan writes the table.
async function alphaUniverse(lse) {
  const found = (await lse.mydata.list()).some((d) => d.name === "alpha_universe");
  if (!found) return new Set();
  const table = await lse.mydata.rows("alpha_universe");
  return new Set((table.fields || []).map((f) => f.name).filter((name) => name !== "time"));
}

// The last row of a table (as `lse.mydata.rows` gives it) whose `field` holds a value, as
// {value, time}. A market has no row on days it did not trade, so "the last row" is not enough.
function alphaLatest(table, field) {
  for (let i = table.rows.length - 1; i >= 0; i--) {
    const row = table.rows[i];
    if (row[field] != null) return { value: row[field], time: row.time };
  }
  return null;
}

// The rows of one of our tables, or null when the scan has not written it yet. Any other failure
// stays an error, so a broken terminal is not shown as "no table yet".
async function alphaTable(lse, name) {
  try {
    return await lse.mydata.rows(name);
  } catch (e) {
    if (String((e && e.message) || e).includes("no dataset named")) return null;
    throw e;
  }
}

// The fixed sentences of a code: each key of `table` (a bit) that is on in `code`, in ascending order.
// A crash flag that turned on is also on, so for the things table only the "turned on" sentence is given.
// The data-check bits 1 and 2 are two other findings, so that rule is not applied to them.
function alphaSentences(code, table, symbol) {
  const bits = Object.keys(table).map(Number).sort((a, b) => a - b).filter((bit) => (code & bit) !== 0);
  const dropOn = table === ALPHA_THINGS && bits.includes(1) && bits.includes(2);
  return bits.filter((bit) => !(dropOn && bit === 1)).map((bit) => table[bit].replace("{symbol}", symbol));
}
