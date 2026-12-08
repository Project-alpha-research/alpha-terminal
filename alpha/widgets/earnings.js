/*__ALPHA_COMMON__*/
// Home earnings: the owner's markets that report in the next 7 days, from the screener's current values.
// A widget of its own so that it draws one table, which their layout needs to give it height.
const mine = await alphaUniverse(lse);
if (!mine.size) {
  ui.text("Your markets show here after the first scan: alpha-terminal scan", { dim: true, small: true });
} else {
  const answer = await alphaScreener({ sort: "days_to_earnings", desc: false, limit: 3000 });
  const due = answer.data.filter(
    (r) => mine.has(alphaColumn(r.symbol)) && r.days_to_earnings >= 0 && r.days_to_earnings <= 7,
  );
  alphaRows(ui, due.map((r) => ({ symbol: r.symbol, date: r.next_earnings_date, days: r.days_to_earnings })), {
    columns: [
      { key: "symbol", label: "Symbol" },
      { key: "date", label: "Date" },
      { key: "days", label: "Days" },
    ],
  }, "No earnings this week for your markets.");
}
ui.text("Earnings dates are the screener's current values; past dates are not kept.", {
  dim: true,
  small: true,
});
