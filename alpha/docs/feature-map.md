# Feature map: from Project-ALPHA to ALPHA Terminal

## What this map is for

The project now builds on a fork of LSE Terminal. LSE's files stay unchanged. Our additions live in `alpha/`. They plug in through LSE's own extension points.

This map takes each entry of ALPHA's capability list and says where it goes. Nothing is lost silently. The source is `docs/roadmap/capabilities.toml` on Project-ALPHA's current main.

Each entry gets one answer:

- **LSE has it.** LSE Terminal already does this job. The note names LSE's feature. We do not carry ALPHA's code.
- **Carried in Phase N.** We move or rebuild the part in `alpha/` in that phase of the fork plan.
- **Retired.** We do not carry it. The note gives the reason from the fork plan or from a recorded owner decision.

A fourth answer, **Open: needs a decision**, marks an entry that the fork plan does not settle. The note states the choice.

The phases are: 0 stand up, 1 Home board, 2 honest numbers, 3 judge and reports, 4 swing toolkit, 5 engines, 6 forward test, 7 Mac app.

The "new home" column names LSE's extension point where one applies:

| Name | What it is |
|---|---|
| provider plug-in | entry point `lse_terminal.providers` |
| indicator plug-in | entry point `lse_terminal.indicators` |
| engine plug-in | entry point `lse_terminal.engines`; ours takes the name `python` |
| dashboard widget | a widget on LSE's Dashboards, fed by a table we import |
| data-library table | a table in LSE's MY DATA store, sent through its import route |
| notebook page | a page written to LSE's Notebook through its API |
| ML job | our own script on LSE's ML job runner (`/api/ml/run-code`) |
| MCP tool | a tool on our own MCP server beside LSE's `/mcp` |
| worker | a job or engine in its own environment under `alpha/workers/` |
| launcher route | a route `/api/alpha/...` served by our launcher wrapper |
| our own screen | a section loaded by our one loader script |

A note that says "phase inferred" means this: the fork plan keeps the part but names no phase. The phase given is the best fit.

## Capabilities

| Capability | What it does | Answer | New home | Note |
|---|---|---|---|---|
| `workstation`: Workstation web app | Opens ALPHA in a browser with charts, research and result screens. | LSE has it | LSE's web app, started by our launcher | LSE's browser app with its tabs takes the place of the Workstation. The plan does not carry the Workstation screens. |
| `price-charts`: Price charts with indicators and patterns | Draws stored prices with indicators and chart patterns. | Carried in Phase 4 | indicator plug-in | LSE has the chart, about 115 indicators and drawing tools. We carry only the pattern and trend-line overlays and four oscillators, each with a look-ahead guard. |
| `market-overview`: Market overview of stored bars | Shows the most traded assets as small charts on one scale. | Carried in Phase 1 | dashboard widgets (Gainers, Losers, Gaps with volume, Near 52-week high) | The four mover widgets read LSE's screener. The old code that ranks stored bars is not moved. |
| `stock-data`: Download and freeze stock and ETF prices | Downloads stock and ETF prices and freezes a checked copy. | LSE has it | provider (LSE data) and MY DATA importer | The download pipeline retires. The frozen, hashed copy comes back in Phase 2: our engine stores a hash of each data frame in the ledger. |
| `intraday-bars`: Intraday bars, one minute to one hour | Downloads, stores and tests bars of any size up to one day. | LSE has it | LSE candles at all timeframes | LSE serves timeframes from tick to one week. Our resample code is not needed. |
| `crypto-data`: Download crypto market data | Downloads crypto prices, trades, derivatives and on-chain data. | Retired | — | The plan retires the download pipeline. LSE data is the main source. Derivatives data: see `crypto-derivatives-context`. |
| `crypto-backfill`: Crypto history download that resumes | Downloads years of exchange history in chunks and resumes. | Retired | — | Download code retires (plan). Its stores stay on disk, read-only. |
| `retained-coverage`: "Are my daily bars complete?" check | Checks daily bars for missing, doubled or misplaced days. | Carried in Phase 1 | worker (daily job) | The plan carries the data check functions and runs them in the daily jobs. The parts tied to download manifests retire. |
| `crypto-snapshots`: Freeze crypto data into exact snapshots | Freezes crypto data into one snapshot and checks it later. | Retired | — | Replaced by the engine's data hash (Phase 2). Old frozen panels stay on disk, read-only, for the judge's calibration (Phase 3). |
| `backtest`: Run a backtest | Simulates a strategy on stored prices with costs. | Carried in Phase 2 | engine plug-in (`python`) | Our engine owns accounting, costs and statistics. A ranking reading across many stocks, funds, coins (also those that left), currencies or futures (`alpha_terminal.research.panel_test`) is in, and so are what a new ranking adds to an old one (`alpha_terminal.research.adds_anything`) and one paper account that holds the top names of a ranking (`alpha_terminal.research.rank_account`). Other portfolio tests and cross-sectional tests come in Phase 5 (Nautilus worker). |
| `run-reports`: Reports, figures and run comparison | Re-opens a stored run, exports figures and compares runs. | Carried in Phase 3 | notebook page (report per idea); dashboard widget (Research runs) | The Research-runs widget comes in Phase 2. The report page per idea comes in Phase 3. |
| `rules-and-scans`: Write trading rules and scan markets | Saves a rule, tests it and scans many markets for it. | Open: needs a decision | — | LSE has strategy scripts but no scanner on your own list. `alpha_terminal.setup_lab.scan_setup` scans the newest list of the bars library, without the small stocks, for a rule through `run_python`. Choice still open: a worker that posts a Home table, or that call plus LSE scripts. |
| `validation-gauntlet`: Statistical checks on a strategy | Runs walk-forward, random-chance and overfitting checks. | Carried in Phase 2 | engine plug-in (walk-forward and permutation test) | All variants kept, deflated Sharpe, overfitting probability, trial count, permutation test. |
| `monte-carlo`: Path-risk simulation | Re-samples recorded results to show how bad a path could get. | Carried in Phase 2 | engine plug-in (Monte Carlo method) | The three return families move with `alpha-validation`. The Kronos family needs Kronos (Phase 4). |
| `front-door`: Front door (`alpha next`) | Says where the project stands and offers three ways to start. | Carried in Phase 1 | launcher route (opens Home); dashboard widgets | Home opens first. The command-line narration is not carried. Tests and ideas show in the Research-runs widget (Phase 2). |
| `idea-card`: Idea card (`alpha idea`) | Writes a short card for an idea before any test. | Carried in Phase 3 | data-library table; notebook page | Phase inferred: the report page per idea in Phase 3 needs the card. The AI writes cards through our MCP tools in Phase 5. |
| `idea-workspace`: Idea workspace (one page per idea) | Shows the whole story of one idea on one screen. | Carried in Phase 3 | notebook page (report per idea) | The plan's report page per idea does this job. `alpha_terminal.ideas.story` writes a second page that tells the way from the claim to the newest result. The React panel is not carried. |
| `forward-follow`: Follow a tested idea on paper | Follows a rule or setup forward on paper in a hash-chained journal. | Carried in Phase 6 | worker (daily job); our own screen (Follow) | The plan names the Follow journal in Phase 6. |
| `portfolio-book`: Portfolio view across strategies | Shows how stored rule tests move together and all paper follows as one account. | Carried in Phase 6 | our own screen (Follow) | Phase inferred: it reads the follow journal. |
| `reserved-period-confirmation`: Confirm one idea once on the reserved period | Tests one frozen rule once on data from 2024-01-01 on. | Retired | — | Owner removed the reserved period on 2026-12-08: tests use all the data. The split reading (Phase 2) shows earlier beside recent years; the forward test (Phase 6) confirms. |
| `follow-today-screen`: Today screen for followed ideas | Shows what is active today among followed ideas. | Carried in Phase 6 | our own screen (Follow); dashboard widget | Home later shows the health of followed ideas. |
| `idea-library`: Library of published ideas (seed library) | Browses a starting map of published ideas and turns one into a card. | Carried in Phase 3 | data-library table; MCP tool (Phase 5) | Phase inferred: it feeds idea cards. The TOML files move as data. A record can hold code: `find_ideas` and `run_idea` (`alpha_terminal.ideas.find`) list and run ideas through `run_python`; `since=` runs one on the long files, `group=` asks a setup of a whole class of markets. The owner's private pages stand beside them on the shelf (`alpha_terminal.ideas.shelf`), outside this repository. |
| `nightly-run`: Nightly real run | Proves each night that the rule and setup paths still work. | Carried in Phase 6 | worker (nightly job) | The plan names the nightly run in Phase 6. |
| `home-backup`: Back up and restore the data home | Writes, checks and restores one archive of the data home. | Open: needs a decision | — | The data now lives in LSE's config folder plus our ledger. Choice: carry the backup for those folders, or retire it. |
| `risk-numbers`: Risk numbers that state their basis | Shows VaR, CVaR and other risk figures with what they measure. | Carried in Phase 2 | engine plug-in | LSE shows VaR and CVaR tiles. Our engine fills them and names its bar range and costs. |
| `prop-firm-check`: Prop-firm challenge check | Scores a strategy against a trading firm's challenge rules. | Carried in Phase 4 | `run_python` | Phase inferred: the plan does not mention it. `challenge` (`alpha_terminal.challenge`) reads what a recorded run would have made of an offer, with every fee and lost attempt counted. The owner types the rules; the presets of `propfirm.py` are not used. |
| `price-forecasts`: Price forecasts with Kronos | Asks Kronos for a range of likely prices and checks past forecasts. | Carried in Phase 4 | ML job (our forecast script) | The plan: "Kronos joins as our own forecast script". |
| `research-cases`: Research cases from idea to decision | Turned an idea into a staged, tracked case. | Retired | — | Owner removed it (2026-11-23). The plan does not carry the research-case machinery. |
| `quick-screening`: Quick idea screening | Runs a fast, recorded first look at many ideas. | Open: needs a decision | — | The plan does not mention it. Choice: carry it as a recorded trial family in the ledger (Phase 2), or retire it. |
| `literature`: Find papers | Searches for papers and keeps local PDFs. | LSE has it | LSE Research articles, PDF reader, `list_research` and `read_research_paper` tools | The plan does not carry the literature worker. |
| `paper-to-experiment`: Link paper claims to experiments | Tied a paper claim to the experiment that tests it. | Retired | — | Owner removed it with the research cases (2026-11-23). Not carried (plan). |
| `ai-tools-connection`: Let an AI assistant use ALPHA's tools | Lets an AI run ALPHA's commands; it can suggest and run, never approve. | Carried in Phase 5 | MCP tool (our MCP server) | Needs the owner's yes to add our server to the Claude CLI settings. The in-product assistant (`alpha assistant`) is not carried. |
| `providers-and-jobs`: Check data providers and background jobs | Shows provider status and long-running jobs. | LSE has it | LSE provider list and ML job monitor | The plan does not carry the job plumbing. A restart-safe job store for long runs comes in Phase 5. |
| `ml-lab`: Machine-learning experiments with Qlib | Trains Qlib models in a separate environment and replays them as a costed backtest. | Carried in Phase 5 | our own code (`alpha_terminal.rank_markets`, called through `run_python`); lab program (LightGBM) | One LightGBM model a year ranks the markets of the bars library and is read only on years it has not seen, after costs, beside models with shuffled labels. |
| `alpha158-v2`: Corrected Alpha158 price features | Older corrected feature set, kept to reproduce stored results. | Open: needs a decision | — | Choice: carry only version 3 into the Qlib worker, or keep version 2 too for old results. |
| `alpha158-v3`: Upstream Alpha158 price features | Computes Alpha158 features with upstream Qlib. | Carried in Phase 5 | lab program (`alpha/workers/lab/alpha158.py`) | The installed Qlib works out the features; `rank_markets` learns from them. |
| `afml-labels-and-weights`: Textbook labels and overlap weights | Labels each event by target, stop or time limit and weighs overlaps. | Open: needs a decision | — | The plan names no AFML worker. Choice: carry it as ML-job scripts in Phase 5, or retire it. |
| `afml-factor-importance`: Which factors the labels lean on | Reports factor importance on purged folds. | Open: needs a decision | — | Same choice as `afml-labels-and-weights`. |
| `afml-purged-cv`: Purged cross-validation | Splits labelled events into purged folds with an embargo. | Carried in Phase 5 | ML job (shared module) | Phase inferred. The plan requires purged cross-validation for our ML scripts. |
| `afml-fracdiff`: Fractional differencing | Makes a price series steadier while keeping its memory. | Open: needs a decision | — | Same choice as `afml-labels-and-weights`. |
| `afml-stats-second-opinion`: Second opinions on luck-adjusted scores | Computes PSR, DSR and PBO with two outside libraries. | Open: needs a decision | — | Choice: carry it with the judge in Phase 3 as a cross-check, or retire it. The plan files the statistics swaps after Phase 2. |
| `qlib-refit`: Qlib model refit evidence | Proves fold-by-fold retraining before trusting predictions. | Open: needs a decision | — | It was shelved in ALPHA. Choice: keep it shelved, or carry it with the Qlib worker in Phase 5. |
| `qlib-in-research-cases`: Qlib models inside research cases | Ran Qlib models through the research-case stages. | Retired | — | Owner removed it with the research cases (2026-11-23). Not carried (plan). |
| `ai-stock-research`: AI stock research loop | Starts RD-Agent on a stock task and checks what it ran, even after a crash. | Carried in Phase 5 | worker (RD-Agent) | RD-Agent runs for hours on a theme and survives a restart. Built: alpha_terminal.research.agent with the worker in alpha/workers/rdagent. |
| `rdagent-idea-journey`: Follow one judged idea through seven steps | Discusses a factor idea before coding, then shows the judged idea. | Carried in Phase 5 | our own screen (Research); MCP tool | Each idea is judged and recorded. |
| `rdagent-workstation-panel`: RD-Agent runs in the Workstation | Shows recorded RD-Agent runs and their figures. | Carried in Phase 5 | our own screen (Research) | The React panel is not carried. The Research section does this job. |
| `rdagent-run-viewer`: RD-Agent's run viewer | Shows a run step by step in RD-Agent's own viewer. | Carried in Phase 5 | worker (RD-Agent) | Moves with the RD-Agent worker. |
| `ai-research-team`: Autonomous AI research team | A team of AI agents works a vague question within a budget. | Carried in Phase 5 | worker (RD-Agent) | Not started in ALPHA. Built as the RD-Agent theme loop. |
| `mac-real-data`: Real data on the owner's machine | States how far real-data use is proven. | Carried in Phase 0 | data audit page | A status line, not code. The Phase 0 data audit takes its place. |
| `macro-context`: Macro data as first published | Reads macro series as known on a chosen date. | Open: needs a decision | — | The plan: "decided after the audit". LSE has macro series but not as first published. The owner's stored FRED files are read as known by `alpha_terminal.context`, on bars and in a strategy script. Choice still open: what updates them, a free provider plug-in or LSE's series with a label. |
| `options-data`: Provider-neutral options data layer | Stores option chains in one shape and reads them point in time. | Open: needs a decision | — | LSE has a live options board. The plan does not say whether a point-in-time store is needed. Choice: rely on LSE's board, or carry the store as a provider plug-in. |
| `rule-test`: Test a trading rule on several assets | Turns an idea spec into rule tests, run files and ledger rows. | Carried in Phase 2 | engine plug-in; run ledger | One ledger row per outside call. |
| `result-diagnostics`: Diagnostic pass and audit on every rule test | Reads facts, benchmarks, sensitivity and audit checks of a rule test. | Carried in Phase 2 | engine plug-in (readings as flat result keys); dashboard widget | Phase 2 names "the honesty readings". |
| `investigation-tools`: Investigation tools (toolbox checks) | Asks of a rule test where its return comes from and when it changed. | Carried in Phase 3 | notebook page (readings); MCP tool (Phase 5) | Phase inferred. Kept by the plan as "the toolbox checks". |
| `price-lookalikes`: Has price action like this happened before? | Finds earlier stretches shaped like the latest bars and what followed. | Carried in Phase 4 | our own code (`alpha_terminal.shapes.lookalike`, called through `run_python`) | The closest earlier stretches, and what followed after 5, 10 and 20 bars after costs, beside random stretches. It needs no lab. |
| `price-novelty`: What is unusual right now? | Scores how unlike all earlier stretches the latest bars are. | Carried in Phase 4 | our own code (`alpha_terminal.shapes.unusual_now`, called through `run_python`); dashboard widget | Each Home market against its own past, most unusual first. The daily scan writes the widget's tables. Both need the lab. |
| `filing-events`: Company filings, earnings dates and insider trades | Reads SEC filings and Form 4 trades as known at a cutoff. | Carried in Phase 4 | our own code (`alpha_terminal.company`, called through `run_python`) | `filings` lists what a company filed, each filing with the moment from which it could be known. Event studies on earnings and insider clusters are not built yet. Needs a contact identity for SEC downloads. |
| `positioning-short-volume-context`: Futures positioning and short volume | Reads CFTC positioning and FINRA short volume as known. | Open: needs a decision | — | The plan does not mention them. The owner's stored files are read as known by `alpha_terminal.context`. Choice still open: what updates them, provider plug-ins where LSE lacks them or nothing. |
| `crypto-derivatives-context`: Crypto funding and open interest | Reads exchange funding and open interest as known. | Open: needs a decision | — | The plan lists a later Home widget for crypto funding but no phase. The owner's stored files are read as known by `alpha_terminal.context`. Choice still open: what updates them, a provider plug-in or nothing. |
| `answer-check`: Check an answer's numbers against the records | Checks drafted numbers and labels against stored facts. | Carried in Phase 2 | our own code (`alpha_terminal.answers.check`, called through `run_python`) | Its number patterns are carried; its citation tags and labels are not. |
| `one-trial-ledger`: One trial ledger | Reads all recorded trials through one view. | Carried in Phase 2 | our own code (run ledger) | The plan carries ALPHA's ledger and its count of earlier looks. |
| `honesty-selftest`: Honesty self-test of the answer checker | Checks planted honest and dishonest answers. | Carried in Phase 2 | our own tests (`alpha/tests/test_check_answer.py`) | Goes with `answer-check`. |
| `family-deflated-sharpe`: Deflated Sharpe over the idea's family | Records the family trial count behind a deflated Sharpe. | Carried in Phase 3 | our own code (`alpha_judge`) | The plan moves the deflation into `alpha_judge`. |
| `inverted-signal-control`: Opposite-direction control | Compares a rule with its opposite direction without a new trial. | Carried in Phase 2 | our own code (`alpha_terminal.stress`, called through `run_python`) | Every trade flipped before the accounting, same dates and costs. |
| `walk-forward-efficiency`: Walk-forward efficiency | Reads the out-of-sample to in-sample return ratio. | Carried in Phase 2 | engine plug-in (walk-forward) | LSE also shows an efficiency ratio, but from best-of-grid folds. Ours keeps all variants. |
| `setup-find`: Find every match of a chart setup | Records every match of a setup and shows contact sheets. | Carried in Phase 4 | our own code (`alpha_terminal.setup_lab.show_setup`, called through `run_python`) | A Notebook page with a small chart of each match: the newest 12, the 3 best and the 3 worst. `confirm_setup` shows the matches, near misses and ordinary dates first, with the outcome hidden; `answer_setup` keeps the owner's yes and no to them. |
| `price-noise`: Price-noise robustness controls | Re-runs perturbed price copies and describes the change. | Carried in Phase 2 | our own code (`alpha_terminal.stress`, called through `run_python`) | One call also shows the opposite direction and nearby settings. |
| `implausibly-good`: Implausible-result flag | Flags an unusually high Sharpe or hit rate. | Carried in Phase 2 | engine plug-in (reading) | Phase inferred: part of the diagnostic pass. |
| `setup-study`: Outcomes after each setup occurrence | Measures returns after matches against drift and random dates. | Carried in Phase 4 | our own code (`alpha_terminal.setup_lab`, called through `run_python`) | Matched random-date controls. `setup_many` pools the bars library without the small stocks, which are read once a week, each class of market apart; its group `crypto-wide` reads all coins, also those that left. `compare_setup` puts five fair comparisons beside one setup. `event_days` reads the days around scheduled US releases. `take_apart` removes the parts of a rule one at a time on the same bars. `candle_table` tests 18 common candles as one family, corrected for their number. |
| `setup-trade`: Trade setup occurrences with declared exits | Measures setup trades after costs, in percent and in R. | Carried in Phase 4 | our own code (`alpha_terminal.setup_lab.trade_setup`, called through `run_python`) | Stop, target and time limit, beside the same exits on random dates. One flat cost a side. Thin-market costs with the EDGE spread estimator are not built. |
| `data-health`: Daily data health report | Checks a daily series for adjustments, gaps and survivorship. | Carried in Phase 1 | worker (daily job) | The plan carries the check functions into the daily jobs. |
| `data-health-on-runs`: Data health on rule tests and setup runs | Records the worst health reading for the data a run used. | Carried in Phase 2 | engine plug-in | Phase inferred: the engine records the data it was fed. |
| `published-factor-reference`: Published factor catalogue and returns | Browses published predictor signals and their published returns. | Carried in Phase 3 | data-library table; MCP tool (Phase 5) | Phase inferred: a toolbox comparison reads it. `published("momentum")` (`alpha_terminal.ideas.published_returns`) shows what an effect earned before and after publication, through `run_python`. |

## Decision cards

These are triage cards in the same file. They are not workflows of their own.

| Card | What it settled | Answer | New home | Note |
|---|---|---|---|---|
| B: Bybit funding-rate download modules | Whether to keep these download modules. | Retired | — | Owner chose DELETE. The plan retires the download code. Some Bybit code is still on main. |
| C: The RD-Agent runtime as a whole | Whether to keep the RD-Agent runtime. | Carried in Phase 5 | worker (RD-Agent) | Owner chose KEEP. |
| 12: Test and web plumbing fixes | Whether to keep test and web plumbing fixes. | Carried in Phase 0 | `alpha/scripts/gate.py` | Only the test isolation carries: each test run gets a temporary config folder and home. The web part goes with the Workstation. |
| 14: Old clean-up programmes | Whether to close the old clean-up plans. | Retired | — | Owner chose DELETE. Nothing on main to carry. |
| E: Duplicate copy of the literature download code | Whether to keep the duplicate. | Retired | — | Owner chose DELETE. The plan does not carry the literature worker. |
| G: Delivery-task pilot | Whether to keep the hand-off pilot. | Retired | — | Owner chose DELETE. Team tooling, not product. Nothing on main to carry. |
| D: QuantPad code | Whether to keep the QuantPad code. | Retired | — | Owner chose DELETE. Only comments and decision records remain on main. |
| N1: Confirm shortlisted RD-Agent factors on the reserved data | Whether RD-Agent finds may use the ten reserved looks. | Retired | — | Owner removed the reserved period on 2026-12-08: tests use all the data. The split reading (Phase 2) shows earlier beside recent years; the forward test (Phase 6) confirms. |
| N2: RD-Agent idea-family failure limit | Whether three near-copies in one round close a family. | Retired | — | Owner's answer of 2026-12-09: no limit. The RD-Agent worker has none. |
| N3: Move RD-Agent research toward stocks and own setups | Where RD-Agent should search. | Carried in Phase 5 | worker (RD-Agent) | Owner chose KEEP. |
| N4: Make the Qlib v3 feature recipe the default | Whether version 3 becomes the default. | Open: needs a decision | — | Still undecided. Linked to `alpha158-v2`. |
| N5: When to resume Workstation screen work | When to build Workstation screens again. | Retired | — | The plan does not carry the Workstation screens. New screens go into LSE's app. |
| N6: Add the purpose and golden paths to CLAUDE.md | Whether builders read the purpose first. | Carried in Phase 0 | `CLAUDE.md` of the new repository | Phase 0 writes the builder rules. |

## Count

There are 86 entries: 73 capabilities and 13 decision cards.

| Answer | Capabilities | Decision cards | All |
|---|---|---|---|
| LSE has it | 5 | 0 | 5 |
| Carried | 48 | 4 | 52 |
| Retired | 7 | 8 | 15 |
| Open: needs a decision | 13 | 1 | 14 |
| **Total** | **73** | **13** | **86** |

Carried, per phase:

| Phase | Capabilities | Decision cards | All |
|---|---|---|---|
| 0. Stand up | 1 | 2 | 3 |
| 1. Home board | 4 | 0 | 4 |
| 2. Honest numbers | 14 | 0 | 14 |
| 3. Judge and reports | 7 | 0 | 7 |
| 4. Swing toolkit | 9 | 0 | 9 |
| 5. Engines | 9 | 2 | 11 |
| 6. Forward test | 4 | 0 | 4 |
| 7. Mac app | 0 | 0 | 0 |

## Kept tools that must not be lost

The plan keeps these tools. Each line names the files on main and the phase that carries them.

| Tool | Files on main | Phase |
|---|---|---|
| Kronos forecasts | `packages/alpha-forecast/` (with the vendored model in `_vendor/kronos/`); `apps/alpha-cli/src/alpha_cli/forecast_cmds.py`, `_forecast.py`, `_forecast_eval.py`, `_forecast_cache.py`; `packages/alpha-validation/src/alpha_validation/forecast_eval.py`, `forecast_calibration.py` | 4 (`price-forecasts`) |
| The four Monte Carlos | Three return families: `packages/alpha-validation/src/alpha_validation/path_montecarlo.py` and `montecarlo.py`. Kronos family: `apps/alpha-cli/src/alpha_cli/monte_carlo_cmds.py`, `_monte_carlo_frames.py`, `_monte_carlo_kronos_report.py`, `_monte_carlo_sources.py`, `_monte_carlo_steps.py` | 2 for the three return families; 4 for the Kronos family (`monte-carlo`) |
| Patterns and trend lines | `packages/alpha-patterns/src/alpha_patterns/` (every module: trend lines, wedges, flags, swings, levels, oscillators and the rest); `apps/alpha-cli/src/alpha_cli/chart_cmds.py`, `chart_pattern_picture.py` | 4 (`price-charts`) |
| neurotrader888 files in `alpha-patterns` | `cmma.py`, `directional_change.py`, `entropy.py`, `flags.py`, `harmonics.py`, `hawkes.py`, `head_shoulders.py`, `indicators.py`, `market_profile.py`, `market_structure.py`, `pips.py`, `reversibility.py`, `runs.py`, `trendline_fit.py`, `visibility.py`, `vsa.py` | 4, as indicator plug-ins |
| neurotrader888 files in `alpha-research` | `packages/alpha-research/src/alpha_research/pip_miner.py`, `retracements.py`, `rolling_pca.py` | 4 (phase inferred: pattern research beside the indicator plug-ins) |
| neurotrader888 files in `alpha-validation` | `packages/alpha-validation/src/alpha_validation/bar_permutation.py`, `mcpt.py`, `metrics.py`, `trade_dependence.py` | 2, moved with the statistics |
| neurotrader888 files in the command-line app | `apps/alpha-cli/src/alpha_cli/_gauntlet.py`, `_mcpt.py`, `_synth.py` (permutation test); `chart_cmds.py` (oscillator overlays) | 2 for the permutation test; 4 for the overlays |
| neurotrader888 file in the data layer | `packages/alpha-data/src/alpha_data/crypto/features.py` (TVL residual) | 4 (phase inferred). The plan retires the download code, so this one function must move out of the data layer as an indicator. Its data source is not settled. |
| neurotrader888 oracles and provenance | `tests/fixtures/neurotrader/*.json` (14 files); `tests/unit/test_*.py` for each port; `tests/oracles/test_metamorphic_bar_permutation.py`; `docs/governance/2026-09-12-neurotrader888-provenance.md`; `.agents/skills/quant-source-verification/SKILL.md` | With their modules (2 or 4) |
| Lookalike and "what is unusual now" | `packages/alpha-patterns/src/alpha_patterns/lookalike.py`; `apps/alpha-cli/src/alpha_cli/lookalike_cmds.py`, `_lookalike_figures.py`, `follow_lookalike.py` | 4 (`price-lookalikes`, `price-novelty`) |
| Setup Lab | `packages/alpha-study/`; `apps/alpha-cli/src/alpha_cli/setup_cmds.py`, `_setup_spec_build.py`; `apps/alpha-cli/src/alpha_cli/spine/setup_*.py`, `contact_sheet.py` | 4 (`setup-find`, `setup-study`, `setup-trade`) |
| The toolbox checks | `apps/alpha-cli/src/alpha_cli/toolbox/` (with `families/`); `tool_cmds.py`; `packages/alpha-validation/src/alpha_validation/attribution.py`, `regimes.py`, `changepoints.py`; tool cards in `research/tools/` | 3, phase inferred (`investigation-tools`) |
| The idea card | `apps/alpha-cli/src/alpha_cli/idea_cmds.py`; `apps/alpha-cli/src/alpha_cli/spine/idea_card.py`, `idea_file.py`, `idea_file_text.py`, `idea_map.py`, `idea_notes.py`, `idea_rdagent.py` | 3, phase inferred (`idea-card`) |
| The seed library | `research/library/published/*.toml`; `apps/alpha-cli/src/alpha_cli/library_cmds.py`; `apps/alpha-cli/src/alpha_cli/spine/library.py`, `library_import.py`, `library_search.py` | 3, phase inferred (`idea-library`) |
| The published-factor catalogue | `research/library/imported/osap/`; `packages/alpha-data/src/alpha_data/context/osap_catalogue.py`, `osap_portfolios.py`; `apps/alpha-cli/src/alpha_cli/toolbox/published_parts.py` | 3, phase inferred (`published-factor-reference`) |
| Forward follow and nightly | `apps/alpha-cli/src/alpha_cli/follow_*.py`; `apps/alpha-cli/src/alpha_cli/nightly_*.py` | 6 (`forward-follow`, `follow-today-screen`, `portfolio-book`, `nightly-run`) |
| RD-Agent | `workers/rdagent/`; `apps/alpha-cli/src/alpha_cli/rdagent_*.py` and `_rdagent_*.py` | 5 (`ai-stock-research` and the RD-Agent rows) |
| Qlib | `workers/qlib/`; `apps/alpha-cli/src/alpha_cli/ml_*.py`, `_ml_replay.py` | 5 (`ml-lab`, `alpha158-v3`) |
| Nautilus | `packages/alpha-backtest/` (pins `nautilus-trader`); its callers `apps/alpha-cli/src/alpha_cli/_runner.py`, `_strategies.py`, `validate_cmds.py`, `spine/controls.py`, `spine/diagnostics.py` | 5 (`backtest`, portfolio re-test). On main it runs in the main environment, not as a worker. |

Each kept tool has a phase in the map. None is marked "Retired" or "LSE has it".
