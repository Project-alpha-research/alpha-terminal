/*__ALPHA_COMMON__*/
// Home news: the screener's latest headline for the owner's markets, then the news wire as it is.
// Headlines are text lines, not table cells: their table cells never wrap and would cut them.
const mine = await alphaUniverse(lse);
ui.text("Your markets", { small: true });
if (!mine.size) {
  ui.text("Your markets show here after the first scan: alpha-terminal scan", { dim: true, small: true });
} else {
  const answer = await alphaScreener({ sort: "news_count_24h", desc: true, limit: 2000 });
  const stories = answer.data
    .filter((r) => mine.has(alphaColumn(r.symbol)) && r.news_count_24h > 0)
    .slice(0, 12);
  if (!stories.length) {
    ui.text("No stories in the last 24 hours for your markets.", { dim: true, small: true });
  }
  for (const r of stories) {
    ui.text(r.symbol + ": " + r.latest_headline);
    // The per-story time: the wire's own time is a 15-minute batch stamp.
    ui.text(
      alphaTime(r.latest_headline_at) + " · " + alphaNum(r.news_count_24h, "count") +
        (r.news_count_24h === 1 ? " story" : " stories") + " in 24 hours",
      { dim: true, small: true },
    );
  }
}
const wire = ((await lse.news()).events || [])
  .slice()
  .sort((a, b) => (a.seendate < b.seendate ? 1 : a.seendate > b.seendate ? -1 : 0))
  .slice(0, 12);
ui.text("Wire", { small: true });
if (!wire.length) ui.text("The wire has no stories now.", { dim: true, small: true });
let batch = null;
for (const e of wire) {
  if (e.seendate !== batch) {
    ui.text("Seen " + alphaTime(e.seendate), { dim: true, small: true });
    batch = e.seendate;
  }
  ui.text(e.headline + (e.source ? " (" + e.source + ")" : ""));
}
ui.text(
  ALPHA_LABEL + " Headlines are live; they are not kept. Wire times are when the GDELT crawl saw a story; " +
    "it reads in 15-minute batches, so stories share a time. All times UTC.",
  { dim: true, small: true },
);
