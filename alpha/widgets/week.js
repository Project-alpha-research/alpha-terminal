/*__ALPHA_COMMON__*/
// Home this week: the economic calendar for the next 7 days. Earnings have their own widget (earnings.js).
const KEY_EVENTS = /FOMC|Fed|Interest Rate|CPI|PCE|Nonfarm|Payrolls|Unemployment Rate|GDP|Retail Sales|PPI/i;
const today = new Date().toISOString().slice(0, 10);
const plus7 = new Date(Date.now() + 7 * 86400000).toISOString().slice(0, 10);

const releases = (await lse.calendar({ region: "US", start: today, end: plus7, limit: 300 }))
  .filter((r) => KEY_EVENTS.test(r.event));
ui.text("Key US releases", { small: true });
const releaseRows = releases.map((r) => ({
  when: r.datetime.slice(5, 16).replace("T", " "),
  release: r.event,
  consensus: r.consensus,
  previous: r.previous,
}));
alphaRows(ui, releaseRows, {
  columns: [
    { key: "when", label: "When (UTC)" },
    { key: "release", label: "Release" },
    { key: "consensus", label: "Consensus", align: "right" },
    { key: "previous", label: "Previous", align: "right" },
  ],
}, "No key US releases this week.");
