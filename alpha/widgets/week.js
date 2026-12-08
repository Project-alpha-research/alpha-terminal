/*__ALPHA_COMMON__*/
// Home this week: the economic calendar for the next 7 days, and earnings for the owner's markets.
const KEY_EVENTS = /FOMC|Fed|Interest Rate|CPI|PCE|Nonfarm|Payrolls|Unemployment Rate|GDP|Retail Sales|PPI/i;
const today = new Date().toISOString().slice(0, 10);
const plus7 = new Date(Date.now() + 7 * 86400000).toISOString().slice(0, 10);

const releases = (await lse.calendar({ region: "US", start: today, end: plus7, limit: 300 }))
  .filter((r) => KEY_EVENTS.test(r.event));
ui.text("Key US releases", { small: true });
ui.table(
  releases.map((r) => ({
    when: r.datetime.slice(5, 16).replace("T", " "),
    release: r.event,
    consensus: r.consensus,
    previous: r.previous,
  })),
  {
    columns: [
      { key: "when", label: "When (UTC)" },
      { key: "release", label: "Release" },
      { key: "consensus", label: "Consensus", align: "right" },
      { key: "previous", label: "Previous", align: "right" },
    ],
  },
);

const mine = await alphaUniverse(lse);
ui.text("Earnings, your markets", { small: true });
if (!mine.size) {
  ui.text("Your markets show here after the first scan: alpha-terminal scan", { dim: true, small: true });
} else {
  const answer = await alphaScreener({ sort: "days_to_earnings", desc: false, limit: 3000 });
  const due = answer.data.filter(
    (r) => mine.has(alphaColumn(r.symbol)) && r.days_to_earnings >= 0 && r.days_to_earnings <= 7,
  );
  if (!due.length) {
    ui.text("No earnings in the next 7 days for your markets.", { dim: true, small: true });
  } else {
    ui.table(
      due.map((r) => ({ symbol: r.symbol, date: r.next_earnings_date, days: r.days_to_earnings })),
      {
        columns: [
          { key: "symbol", label: "Symbol" },
          { key: "date", label: "Date" },
          { key: "days", label: "Days" },
        ],
      },
    );
  }
}
ui.text(ALPHA_LABEL + " Earnings dates are the screener's current values; past dates are not kept.", {
  dim: true,
  small: true,
});
