# Home board widgets

This folder holds the Home board for their Dashboards: one `.js` file per widget (the four
mover widgets share `movers.js`), `_common.js` (code shared by every widget), and `home.json`
(board id and name; each widget's id, title, file, width `w`, height `h`, refresh `every` and the
optional `vars`). `alpha/terminal/alpha_terminal/home/board.py` turns
these files into the stored board, and `alpha-terminal seed-home` puts it on their dashboard.

A widget only draws: it reads through `lse.*`, draws through `ui.*`, and does no maths. There are
two exceptions. First, the screener: `lse.screener()` drops its options in this release (their
`widget.js` line 70), so a widget reads the screener through `alphaScreener` in `_common.js`, which
asks the page directly. Do not use `lse.screener()` for sorted or limited rows: it gives 200
unsorted rows. Second, the movers' row filter (scope and floor in `movers.js`): it compares screener
fields with constants and shows no number it made. Do not copy it for anything that shows a
computed number.

The three files in `ui/` are not widgets. They are the scripts ALPHA adds to their page (see
`alpha/terminal/alpha_terminal/assistant_claude.py`). `ui/assistant.js` and `ui/ui.js` run directly
before their `app.js`. The first chooses Claude on a fresh page and warns when an
assistant on LSE's servers is chosen. The second adds the ALPHA button with its panel to the top bar, and
puts five start buttons above the message box of an empty chat. The panel's list is
the folder `alpha/terminal/alpha_terminal/tools/` and its routes are in `alpha_panel.py` beside it. A click
fills the message box and never sends; a draft in the box stays, with the prompt under it. An entry with `page:` opens a page of theirs; with
`page:/api/alpha/` it opens a page of ours in a new tab.

`ui/after.js` runs directly after their `app.js`, because it wraps functions that exist only then. It
prints our lines under the report of RUN (the words come from
`alpha/terminal/alpha_terminal/engine/run_lines.py`), says "The script is empty." on an empty file
and that a page of the library is no script, draws the Dashboard again after a change of theme, shows an
answer of the hidden `#status` in one line at the bottom of the page, starts the folders `alpha-library`
and "ALPHA Home" closed, and says above the Manual backtest what a lot is.

## Numbers and times

Every number the movers (Gainers, Losers, Gaps, Highs) and News show goes through `alphaNum(v, kind)` and every time through
`alphaTime(t)`, both in `_common.js`. `movers.js` and `news.js` never call `toFixed` or
`toLocaleString` (a test checks it). Widgets that pass `decimals` to `ui.number` or `ui.table` may
move to `alphaNum` in their own order.

## Words on the page

`Readings; no tested edge.` and the footer line (`UTC daily bars; last bar <date>; survivors only.`)
live in the status widget (`status.js`) only, both from `bars.py` through tokens. A widget draws
neither, and its own footer holds only what is true of that widget. The breadth widget reads the
bars library and not the Home markets, so its footer says itself that the library holds survivors
only. The daily brief carries the same
two lines.

## How old the data is

Trend, momentum, volatility, things to know, breadth and the small charts call `alphaAge(ui, time)` of `_common.js`
before they draw a reading, with the newest time of the table they read. It draws a red number of
days when the data is more than 5 days old, and nothing before that: a long weekend is normal. In
the tests the clock stands on 2026-12-08, in the week of the fixtures (`now` of `runWidget` moves it).
Matches today calls it too, with the newest bar day of its setups.

## One table a widget

A widget draws at most one table. Their rule `.w-table{flex:1 1 auto;min-height:0;overflow:auto}`
(`dash.js`) makes each table a flex child that can shrink to nothing. `alphaRows` in `_common.js` keeps a
table at 140 pixels or more and the widget scrolls; when the table is wider than its box, a small line under it says so; two tables in one box would still leave little of each. A harness test
(`test_board.mjs`, "no widget draws more than one table") runs every widget of the board and fails on a second table.

## Tables

A table goes through `alphaColumns(rows, columns)` in `_common.js`, so a number column and the next
column stay apart (their table pads a right cell on the left only and a left cell on the right only).
Every table is drawn by `alphaRows(ui, rows, options, none)`, never by `ui.table` directly: it keeps the
least height, and it words an empty table. Their table with no rows draws
its column heads and a "No rows" line, which reads as a fault, so a plain sentence takes its place. A test runs the whole board and fails
on a table with no rows or on two columns that run together.

## Names of markets

The library keeps a market as a column name (`btc_usd`, `brk_b`, `panel_stock`). Each widget shows it through
`alphaMarket(name)` of `_common.js`: `BTC/USD`, `BRK.B`, "All stocks". The daily brief names a market with
`market_name` of `markets/tables.py`, the same rule in Python; its list of currencies fills the token in `_common.js`.

## Before the first scan

A widget without its table says so in its own sentence, then `ALPHA_START_SCAN` of `_common.js`: where the
owner starts a scan. A widget never names a command, because the owner has no place to type one.

## Text in a table

A table holds numbers only, so a text travels as a column name `x_...<its UTF-8 in hex>` with 1 on its row:
the names of the followed ideas and the reason of a failed repeat. `alphaFromHex(hex)` of `_common.js` reads it.

## A source that may fail

A widget with several sources reads each live one through `alphaSource(ui, what, read)` of `_common.js`. When
it fails, one dim line says "<what> could not be read: <their sentence>", the answer is null, and the rest of
the widget is drawn. A widget with one source lets the error end it, as their dashboard shows it.

## One file, several widgets

A `home.json` entry may carry an object `"vars"`. `build_board()` puts
`const ALPHA_VARS = <the object as JSON>;` where the file holds the vars token (a slash-star,
`__ALPHA_VARS__`, star-slash comment); an entry with no `"vars"` gets `{}`, and a file with no token is left as it is.
`movers.js` is the one file of the four mover widgets; each draws the section `ALPHA_VARS.section` names.

## Tokens

A widget file is plain text with tokens that `build_board()` fills before it stores the code:

- `/*__ALPHA_VARS__*/` becomes `const ALPHA_VARS = ...;` from the `"vars"` of the `home.json` entry. It is filled
  first, before the file's other tokens, and it is not a key of `board.tokens()`.
- `/*__ALPHA_COMMON__*/` becomes the text of `_common.js`. It is filled next.
- Every other `__ALPHA_*__` token is one key of `board.tokens()`.
- A `__ALPHA_` that no replacement fills makes the build fail.

## Limits

Their dashboard cuts or changes what is past its limits, so `build_board()` refuses a board with
code over 60000 characters, a size outside the grid, a refresh it does not offer, a long id, title
or name, a repeated id, or more than 60 widgets.

## Tests

`uv run --project alpha pytest alpha/tests/test_widgets.py` writes the board, then runs `node --test` on `alpha/tests/widgets/test_*.mjs`. They load
their own `dash.js` and run each widget against it. Node 18 or newer is needed.
