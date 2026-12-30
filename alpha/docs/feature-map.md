# Left out, and why

What ALPHA can do stands in the panel and in its list, `terminal/alpha_terminal/tools/`: one small
file for each tool. This page names only what is not built, each with its one reason. When one of
these is built, its line goes.

## By the owner's decision

- `textbook-labels`: labels by target, stop or time limit, their overlap weights, and which factors those labels lean on. They do not help a swing trader soon.
- `fractional-differencing`: a steadier price series that keeps some memory. The same reason.
- `macro-first-published`: a source that brings macro data as first published. The same reason. Outside values that are stored here with their day are read as they were known that day.
- `alpha158-v2`: the second version of the Alpha158 price features. It only served old stored results.
- `mac-app`: a Mac app of our own. The icon and the terminal that is always on do the same job.
- `reserved-period`: years that are kept back for one last look. Tests use all the data; new days on paper are the clean test.
- `research-cases`: an idea that goes through fixed stages with a decision at the end. A saved idea with its page and its story does this job.
- `family-limit`: a stop after three near copies of an idea by the research agent. No limit decides here; each try is counted.
- `old-programmes`: the old clean-up programmes and the pilot of the delivery tasks. They were tools of the team and not product.
- `quantpad`: the code of QuantPad. The owner chose to delete it.

## Because it is against what ALPHA is for

- `broker-orders`: ALPHA follows ideas on paper and sends no order.
- `too-good-stop`: a result that looks too good is not held back. The look-ahead check and the count of tries stand beside it.
- `high-frequency`: trades within seconds. One person with a small account has no edge there.

## Because LSE Terminal does it

- `workstation`: the web pages of the old product. LSE's pages took their place.
- `price-downloads`: our own programs that fetched prices, of coins too, and went on after a break. LSE's market data and its import into My Data do this.
- `paper-search`: our own search for papers. LSE's Research page has it.

## Because something here is enough for now

- `frozen-snapshots`: fixed copies of the coin prices. The engine keeps a hash of the data of each run instead.
- `outside-data-update`: a job that brings the macro, futures-position, short-volume and coin funding files up to date, with the old programs that fetched the funding. `alpha_terminal.context` reads the files on this computer and says on which day they end.
- `option-chain-store`: old option chains, kept as they stood on each day. The daily scan keeps a few option values for each stock, and LSE's options board shows the chains of today.
- `second-statistics-library`: outside libraries as a second opinion on the deflated Sharpe and the chance of overfitting. The tests compare these numbers with a second version of our own.
- `refit-evidence`: Qlib's records of each time a model was fitted again. `alpha_terminal.rank_markets` fits one model for each year, on the days before it.
