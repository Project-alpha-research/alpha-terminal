What is built is in `alpha/terminal/alpha_terminal/tools/`, one tested file for each tool; this page names only what of Project-ALPHA is not here.

# Left out, and why

Retired:

- Crypto download and its resuming backfill: LSE is the main source; the older files are only read.
- Frozen crypto snapshots: the engine keeps a hash of the data of each run instead.
- The one look at a reserved period, for ideas and for RD-Agent factors: the owner removed that period on 2026-12-08; tests use all the data.
- Research cases, with their links from paper to experiment and their Qlib models: the owner removed them on 2026-11-23.
- Bybit funding download modules: the owner chose to delete them.
- The old clean-up programmes: the owner chose to delete them.
- The second copy of the literature download code: the owner chose to delete it.
- The delivery-task pilot: the owner chose to delete it; it was team tooling and not product.
- QuantPad code: the owner chose to delete it.
- A limit on failed RD-Agent idea families: the owner wants no limit (2026-12-09).
- The Workstation screens: new screens go into LSE's app.

Still open:

- Factor importance and fractional differencing: no code of Project-ALPHA is here; `alpha_terminal.trade_filter` weighs overlapping trades and says which columns its model used; decide whether the rest is still needed.
- A second opinion on PSR, DSR and PBO from outside libraries: the tests already compare them with our own second version; decide whether that is enough.
- Qlib refit evidence, and version 2 of the Alpha158 features: `alpha_terminal.rank_markets` uses version 3; decide whether the other two are still needed.
- What updates the macro, futures-position, short-volume and crypto funding files: `alpha_terminal.context` reads them as known on each day, but nothing updates them.
- A point-in-time store of option chains: the daily scan keeps a few option values for each stock and no chains; decide whether that is enough beside LSE's options board.
