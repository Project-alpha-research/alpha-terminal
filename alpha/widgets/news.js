/*__ALPHA_COMMON__*/
// Home news: the screener's latest headline for the owner's markets, then the news wire as it is.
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
  } else {
    ui.table(
      stories.map((r) => ({ symbol: r.symbol, headline: r.latest_headline, stories: r.news_count_24h })),
      {
        columns: [
          { key: "symbol", label: "Symbol" },
          { key: "headline", label: "Headline" },
          { key: "stories", label: "Stories 24h" },
        ],
      },
    );
  }
}
const wire = ((await lse.news()).events || [])
  .slice()
  .sort((a, b) => (a.seendate < b.seendate ? 1 : a.seendate > b.seendate ? -1 : 0))
  .slice(0, 12);
ui.text("Wire", { small: true });
ui.table(
  wire.map((e) => ({ time: e.seendate, source: e.source, headline: e.headline })),
  {
    columns: [
      { key: "time", label: "Time" },
      { key: "source", label: "Source" },
      { key: "headline", label: "Headline" },
    ],
  },
);
ui.text(ALPHA_LABEL + " Headlines are live; they are not kept.", { dim: true, small: true });
