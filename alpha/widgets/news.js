/*__ALPHA_COMMON__*/
// Home news: the screener's latest headline for the owner's markets, then the news wire as it is.
// Headlines are text lines, not table cells: their table cells never wrap and would cut them.
// The screener's news_count_24h is not reliable (a count of 1 can sit beside a headline months old),
// so a story counts as fresh by its own time only. 72 hours covers a weekend.
const FRESH_MS = 72 * 3600000;
const STORIES = 12;
const mine = await alphaUniverse(lse);
ui.text("Your markets", { small: true });
if (!mine.size) {
  ui.text("Your markets show here after the first scan: alpha-terminal scan", { dim: true, small: true });
} else {
  const answer = await alphaSource(ui, "The stories of your markets",
    () => alphaScreener({ sort: "latest_headline_at", desc: true, limit: 5000 }));
  const now = Date.now();
  const stories = (answer ? answer.data : [])
    .filter((r) => mine.has(alphaColumn(r.symbol)) && r.latest_headline && alphaTime(r.latest_headline_at) !== "–")
    .map((r) => ({ r, at: Date.parse(r.latest_headline_at) }))
    .filter((s) => Number.isFinite(s.at) && now - s.at <= FRESH_MS)
    .sort((a, b) => b.at - a.at)
    .slice(0, STORIES);
  if (answer && !stories.length) {
    ui.text("No story in the last 3 days for your markets.", { dim: true, small: true });
  }
  for (const { r } of stories) {
    ui.text(r.symbol + ": " + r.latest_headline);
    // The per-story time: the wire's own time is a 15-minute batch stamp.
    ui.text(alphaTime(r.latest_headline_at), { dim: true, small: true });
  }
}
ui.text("Wire", { small: true });
const feed = await alphaSource(ui, "The wire", () => lse.news());
const wire = ((feed && feed.events) || [])
  .slice()
  .sort((a, b) => (a.seendate < b.seendate ? 1 : a.seendate > b.seendate ? -1 : 0))
  .slice(0, 12);
if (feed && !wire.length) ui.text("The wire has no stories now.", { dim: true, small: true });
let batch = null;
for (const e of wire) {
  if (e.seendate !== batch) {
    ui.text("Seen " + alphaTime(e.seendate), { dim: true, small: true });
    batch = e.seendate;
  }
  ui.text(e.headline + (e.source ? " (" + e.source + ")" : ""));
}
ui.text(
  "Headlines are live; they are not kept. Wire times are when the GDELT crawl saw a story; " +
    "it reads in 15-minute batches, so stories share a time. All times UTC.",
  { dim: true, small: true },
);
