# ALPHA Terminal

This repository is LSE Terminal (upstream: londonstrategicedge/lse-terminal) plus our additions.
It helps one retail swing trader find and keep an edge. It never does high-frequency work.

## The one hard rule

Their files stay as upstream wrote them. Their files are everything outside `alpha/`, `.github/`
and `CLAUDE.md`. Put every change under `alpha/`. Never edit, move, format or delete a file of
theirs, and never add a file beside theirs. The check fails when you do. If a request cannot be done
inside `alpha/`, change nothing and say why in one paragraph.

## Layout

- `alpha/terminal/alpha_terminal/`: launcher, plug-ins, daily jobs, our routes.
- `alpha/packages/`: parts carried from Project-ALPHA; changed only through
  an order that names the file.
- `alpha/widgets/`: the Home board and its widgets.
- `alpha/tests/`: our tests. Their `tests/` folder is theirs.
- `alpha/scripts/gate.py`: the one check.

## Commands

- `uv run --project alpha python alpha/scripts/gate.py check`: run this before you finish.
- `uv run --project alpha pytest alpha/tests/<file>::<test>`: one test.

## How to add a feature (their style, plus ours)

1. Use their extension points first: a provider, an indicator or an engine through the entry-point
   groups `lse_terminal.providers`, `lse_terminal.indicators`, `lse_terminal.engines`; a dashboard
   widget; a table in the data library; a notebook page; `USER.md`.
2. A new feature is a new small module with its own tests. Keep a file under 400 lines and a
   function under 80.
3. Import packages are named `alpha_*`. Never name a package `alpha`, `tests`, `tools` or `scripts`:
   the repository root is on `sys.path`.
4. Each module starts with a docstring: what it is, and why it is built this way. A comment gives
   the reason, not the mechanics.
5. An error is a plain sentence the user can act on. Catch the exact error, never a bare
   `except Exception`.
6. Files we store are written with `alpha_terminal/files.py`: it writes a temporary file
   and puts it in place.
7. A widget draws; it does not calculate. All maths is tested Python.
8. Use a proven library before you write code: pandas, statsmodels, arch, scipy, TA-Lib, STUMPY.
9. A function the assistant can call has its own small file in
   `alpha/terminal/alpha_terminal/tools/`. A test checks it.
10. A printed text uses `alpha_terminal/text.py`. A new reading gets its plain name in
    `reports/labels.py`.

## Never break these

- No look-ahead. A value at bar t uses only data known at the close of bar t. Each calculation has
  a test that changes later data and proves earlier output does not move.
- Never weaken, skip or delete a test to make the check pass.
- Nothing blocks research or withholds a result. A problem is a flag and a plain sentence on the
  result. No cut-off decides. No verdict words (passed, failed, supported, rejected, grades).
- A new research rule (a lock, a limit, a refusal, a forced label) needs named evidence and the
  owner's yes. Do not carry one from the old product by habit.
- A reading is not a test: Home tables are readings. Home says so once, not on every widget.
- Tests use all the data up to today. Each result shows its earlier years beside its recent years
  (the split reading). The forward test on new data is the confirmation. There is no reserved period.
  The edge hunt searches on the years to 2022 and, in large groups, half of the markets, and reads
  the rest once for each idea; nothing is locked or hidden (owner's yes, 2026-12-28).
- Every tested number states its commission. A commission of 0 is allowed; the result then says
  "not after costs". Every test is recorded in the ledger. When the record cannot be written, the
  result is still returned and says "not recorded" loudly.
- No real results, account data, keys or owner material in this repository. It is public.
- Tests never touch the real home folder. They use the temporary folders the check provides.
- In a comment on a marked line inside one of their files, never name a broker or an exchange.

## Data rules

Facts and evidence: `alpha/docs/data-facts.md`.

- Drop the newest bar (still forming) and, for stocks, weekend stub bars.
- A daily bar is a UTC calendar day with extended hours. Say so once on each page that shows daily
  readings.
- Stock lists hold survivors only: delisted names are absent. Say so once on each page.
- Never use current-only screener fields (earnings and the like) in a test.
- LSE's bars start at the plan's 120-month window; 29 US names go back further through `import_long`.
  Tests use all of it, up to today.
- After a plan upgrade, measure the data facts again.
