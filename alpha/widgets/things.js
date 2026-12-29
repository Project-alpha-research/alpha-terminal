/*__ALPHA_COMMON__*/
// Home things to know: what changed in the owner's markets at the last completed bar, and the
// key events of the week. Python computed the codes; every sentence here is fixed text.
const KEY_EVENTS = /FOMC|Fed Interest Rate|CPI|Nonfarm Payrolls|PCE/i;
const WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
const things = await alphaTable(lse, "alpha_things");
const check = await alphaTable(lse, "alpha_data_check");
const universe = await alphaTable(lse, "alpha_universe");
const short = await alphaTable(lse, "alpha_short_history");
if (!things && !check) {
  ui.text("Nothing to know yet. Run: alpha-terminal scan", { dim: true });
} else {
  alphaAge(ui, (things || check).rows.at(-1)?.time);
}

const fieldsOf = (table) => (table ? table.fields.map((f) => f.name).filter((n) => n !== "time") : []);

// A market speaks only when its latest value sits on the latest bar of its own class: a stock that
// did not trade at the other stocks' last bar is stale, while a stock's Friday bar is still current
// on a weekend that only crypto has rows for. A market with no class code is a group of its own.
const latest = [];
const groupDay = {};
for (const name of fieldsOf(things)) {
  const found = alphaLatest(things, name);
  if (!found) continue;
  const cls = universe ? alphaLatest(universe, name) : null;
  const group = cls ? "class " + cls.value : "own " + name;
  const day = alphaDay(found.time);
  latest.push({ name, value: found.value, day, group });
  if (!groupDay[group] || day > groupDay[group]) groupDay[group] = day;
}
const thingSentences = latest
  .filter((m) => m.day === groupDay[m.group])
  .flatMap((m) => alphaSentences(m.value, ALPHA_THINGS, m.name.toUpperCase()));

// The scan counts the bars of a market that has too few; without a count the general sentence stands.
// The builder fills the token with that finding's bit and its sentence with {symbol}, {needed}, {bars}.
const ALPHA_SHORT = __ALPHA_SHORT__;
const wordsFor = (name) => {
  const bars = short && alphaLatest(short, name);
  if (!bars) return ALPHA_FINDINGS;
  const counted = ALPHA_SHORT.sentence
    .replace("{needed}", alphaLatest(short, "needed").value).replace("{bars}", bars.value);
  return { ...ALPHA_FINDINGS, [ALPHA_SHORT.bit]: counted };
};
const findingSentences = fieldsOf(check).flatMap((name) => {
  const found = alphaLatest(check, name);
  return found && found.value > 0 ? alphaSentences(found.value, wordsFor(name), name.toUpperCase()) : [];
});

// Drawn before the two live sources are read: one of them can fail, and these are on this computer.
for (const sentence of thingSentences) ui.text(sentence);
if (findingSentences.length) ui.text("Data check", { small: true });
for (const sentence of findingSentences) ui.text(sentence);

const today = new Date().toISOString().slice(0, 10);
const plus7 = new Date(Date.now() + 7 * 86400000).toISOString().slice(0, 10);
// Their calendar gives UTC times as "YYYY-MM-DDTHH:MM:SS", so the weekday is read from the date part.
const events = await alphaSource(ui, "This week's events",
  () => lse.calendar({ region: "US", start: today, end: plus7, limit: 300 }));
const eventSentences = (events || [])
  .filter((r) => KEY_EVENTS.test(r.event))
  .map((r) => {
    const weekday = WEEKDAYS[new Date(r.datetime.slice(0, 10) + "T00:00:00Z").getUTCDay()];
    return weekday + " " + r.datetime.slice(11, 16) + " UTC: " + r.event + ".";
  });
for (const sentence of eventSentences) ui.text(sentence);

const mine = await alphaUniverse(lse);
const answer = mine.size
  ? await alphaSource(ui, "Earnings dates",
    () => alphaScreener({ sort: "days_to_earnings", desc: false, limit: 3000 }))
  : { data: [] };
const earningSentences = ((answer && answer.data) || [])
  .filter((r) => mine.has(alphaColumn(r.symbol)) && r.days_to_earnings >= 0 && r.days_to_earnings <= 7)
  .map((r) => String(r.symbol).toUpperCase() + " reports earnings on " + r.next_earnings_date + ".");
for (const sentence of earningSentences) ui.text(sentence);

if (events && answer && !thingSentences.length && !findingSentences.length && !eventSentences.length && !earningSentences.length) {
  ui.text("Nothing new at the last bar.", { small: true });
}
