// Shared by every Home widget; the board builder puts this text where a widget has the common token.
// Why: one date rule and one table rule, so no widget words or draws a reading differently from another.

// The two lines the Home page carries once, in the status widget only; no other widget draws them.
// The board builder fills the tokens from bars.py, so the page and the daily brief say the same words.
const ALPHA_NO_EDGE = __ALPHA_NO_EDGE__;
const ALPHA_FOOTER = __ALPHA_FOOTER__;

// The class code the alpha_universe table stores, as a word. The board builder fills the token.
const ALPHA_CLASSES = __ALPHA_CLASSES__;

// The volatility state code the alpha_vol_state table stores, as a word. The board builder fills the token.
const ALPHA_VOL_WORDS = __ALPHA_VOL_WORDS__;

// The sentence of each bit of an alpha_things code, and of each bit of an alpha_data_check code.
// The board builder fills the tokens. `{symbol}` in a sentence is put in place by alphaSentences.
const ALPHA_THINGS = __ALPHA_THINGS__;
const ALPHA_FINDINGS = __ALPHA_FINDINGS__;

// What a widget says after "no table yet". The owner has no place to type a command.
const ALPHA_START_SCAN = "The daily scan makes it. To start one now: ALPHA, System, Scan now.";

// `t` is epoch seconds or a "YYYY-MM-DD hh:mm:ss" string; the answer is the UTC day, or "".
function alphaDay(t) {
  if (t == null) return "";
  if (typeof t === "number") return new Date(t * 1000).toISOString().slice(0, 10);
  return String(t).slice(0, 10);
}

// Says at the top of a widget how old its data is, when that is more than a long weekend. `time` is
// the newest time of the table the widget reads. A number, because their `ui.text` has no red.
function alphaAge(ui, time) {
  const day = Date.parse(alphaDay(time));
  if (!Number.isFinite(day)) return;
  const days = Math.floor(Date.now() / 86400000) - Math.floor(day / 86400000);
  if (days > 5) ui.number(days, { label: "days old: old data", tone: "down", decimals: 0 });
}

// The footer line for the last completed UTC day `day` ("YYYY-MM-DD"); "not known" when there is none.
function alphaFooter(day) {
  return ALPHA_FOOTER.replace("{day}", day || "not known");
}

// Their `ui.table` pads a right-aligned cell on the left only and a left-aligned cell on the right only,
// so a left column straight after a number column runs into it. Their rule for "right" is copied here
// (widget.js, function `table`; a test fails when it changes): `align: "right"`, or no `align` and the
// first 20 rows hold only finite numbers or null. A column that follows a right column is made right too.
// Returns new column objects; `columns` and `rows` are not changed.
function alphaColumns(rows, columns) {
  const isNumber = (key) =>
    rows.length > 0 && rows.slice(0, 20).every((r) => r == null || r[key] == null || Number.isFinite(r[key]));
  let afterRight = false;
  return columns.map((c) => {
    const out = afterRight ? { ...c, align: "right" } : { ...c };
    afterRight = (out.align || (isNumber(c.key) ? "right" : "left")) === "right";
    return out;
  });
}

// Their table with no rows draws its column heads and a "No rows" line, which reads as a fault; say it in a sentence.
// Their table may shrink to nothing when the text under it fills the box, so it gets a least height here
// and the widget scrolls instead.
function alphaRows(ui, rows, options, none) {
  if (rows.length === 0) {
    ui.text(none, { dim: true, small: true });
    return;
  }
  const table = ui.table(rows, options);
  table.style.minHeight = "140px";
  // Hidden until the table has its place: a widget is drawn before it is on the page, and has no width there.
  const more = ui.text("Move the table sideways for more columns.", { dim: true, small: true });
  more.style.display = "none";
  new ResizeObserver(() => {
    more.style.display = table.scrollWidth > table.clientWidth ? "" : "none";
  }).observe(table);
}

// Every Movers and News number goes through here, so no widget shows a figure to a different precision.
// kinds: "price" (2 decimals, 4 under 1), "pct" (1 decimal with a sign), "times" (1 decimal, "×"),
// "count" (whole), "money" ("$" with k, m, bn). Not a finite number: "–", as their tables show.
function alphaNum(v, kind) {
  const digits = (x, min, max) =>
    x.toLocaleString("en-GB", { minimumFractionDigits: min, maximumFractionDigits: max });
  if (kind === "price" || kind === "pct" || kind === "times" || kind === "count" || kind === "money") {
    if (typeof v !== "number" || !Number.isFinite(v)) return "–";
  } else {
    throw new Error("alphaNum has no kind named " + kind + ".");
  }
  if (kind === "price") return digits(v, Math.abs(v) >= 1 ? 2 : 4, Math.abs(v) >= 1 ? 2 : 4);
  if (kind === "times") return digits(v, 1, 1) + "×";
  if (kind === "count") return digits(v, 0, 0);
  if (kind === "pct") {
    const text = digits(Math.abs(v), 1, 1);
    return text === "0.0" ? text : (v < 0 ? "-" : "+") + text;
  }
  const a = Math.abs(v);
  const unit = a >= 1e9 ? "bn" : a >= 1e6 ? "m" : a >= 1e3 ? "k" : "";
  const scale = unit === "bn" ? 1e9 : unit === "m" ? 1e6 : unit === "k" ? 1e3 : 1;
  return (v < 0 ? "-$" : "$") + digits(a / scale, 0, 1) + unit;
}

// A UTC time as "7 Dec 11:45 UTC". Takes the wire's compact stamp (20261207T114500Z, seconds
// and Z optional) or an ISO time with Z or an offset. Anything else: "–".
// A time with no zone is refused, because Date.parse would read it as local time.
function alphaTime(t) {
  if (typeof t !== "string") return "–";
  let ms = NaN;
  const compact = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})?Z?$/.exec(t);
  if (compact) {
    const [y, mo, d, h, mi, s] = compact.slice(1).map((x) => (x === undefined ? 0 : Number(x)));
    ms = Date.UTC(y, mo - 1, d, h, mi, s);
    const back = new Date(ms);
    // A stamp like month 13 rolls over into another date; that is not a time.
    if (!Number.isFinite(ms) || back.getUTCMonth() !== mo - 1 || back.getUTCDate() !== d ||
        back.getUTCHours() !== h || back.getUTCMinutes() !== mi) return "–";
  } else if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:\d{2})$/.test(t)) {
    ms = Date.parse(t);
  }
  if (!Number.isFinite(ms)) return "–";
  const at = new Date(ms);
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const two = (n) => String(n).padStart(2, "0");
  return at.getUTCDate() + " " + months[at.getUTCMonth()] + " " + two(at.getUTCHours()) + ":" +
    two(at.getUTCMinutes()) + " UTC";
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

// A stored column name as the owner knows the market. The library keeps a to z, 0 to 9 and _ of a name, so
// only the last part can say what stood before it: a currency makes a pair, one letter a class of a share.
// A name with `panel_` stands for a group of markets; one that is not in the list is a list of your own.
// The daily brief has the same rule in Python (`market_name` in markets/tables.py; a test compares the two), and
// the board builder fills the list of currencies from there.
const ALPHA_CURRENCIES = __ALPHA_CURRENCIES__;
const ALPHA_GROUPS = {
  panel_stock: "All stocks", panel_etf: "All ETFs", panel_crypto: "All coins",
  panel_crypto_wide: "All coins, with those that left", panel_small: "All small stocks", panel_all: "All markets",
};
function alphaMarket(name) {
  if (name.startsWith("panel_")) return ALPHA_GROUPS[name] || "A list of markets";
  const cut = name.lastIndexOf("_");
  const last = name.slice(cut + 1);
  const mark = cut < 1 ? "" : ALPHA_CURRENCIES.includes(last) ? "/" : /^[a-z]$/.test(last) ? "." : "";
  return (mark ? name.slice(0, cut) + mark + last : name).toUpperCase();
}

// A text that a table carries in the name of a column: the hex of its UTF-8 bytes. The library keeps only
// a to z, 0 to 9 and _ of a name, so this is the way to get a text back letter for letter.
function alphaFromHex(hex) {
  return new TextDecoder().decode(Uint8Array.from(hex.match(/../g), (byte) => parseInt(byte, 16)));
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

// What `read` gives, or null after one dim line that says why: `what` and the sentence of the error.
// For a source beside others, so that one that fails (no data key, no network) does not end the widget.
async function alphaSource(ui, what, read) {
  try {
    return await read();
  } catch (e) {
    ui.text(what + " could not be read: " + String((e && e.message) || e), { dim: true, small: true });
    return null;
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
