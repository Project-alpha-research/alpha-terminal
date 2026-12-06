# Measured facts the design rests on

Each fact below was proven by running the terminal on Linux, not by reading code. The base is
upstream release 0.1.13 (`alpha/UPSTREAM_BASE`). Measure again after each upstream merge.

## Install and run

- The terminal installs from source on Linux with Python 3.12 and uv. Its pinned data client
  installs from PyPI.
- `lset --no-browser` serves on `127.0.0.1:7787`. `LSE_TERMINAL_CONFIG_DIR` and
  `BRUE_CONNECT_HOME` move its two state folders.
- Their editable install puts the repository root on `sys.path`. Name our import packages
  `alpha_*`. A package named `alpha`, `tests`, `tools` or `scripts` clashes with a root folder.

## Plug-ins (entry points from a separate package)

- `lse_terminal.providers`: a provider loads and serves candles. It must set `is_custom = True`,
  or the remote directory can hide it.
- `lse_terminal.indicators`: an indicator registers when its module is imported.
- `lse_terminal.engines`: a subclass of their `PythonRunner` with `name = "python"` takes the
  place of their engine. The Run route, the Monte Carlo route and the assistant's `run_backtest`
  tool all reach it.
- A flat key added to the result's `stats` reaches the assistant's tool answer. A nested value
  prints as a raw dictionary there, so readings must be flat keys.
- A plug-in that fails to load is only logged. Nothing on screen says so. The launcher must check
  that our engine is the active one.

## Home tables (their Dashboards plus their data library)

- A table goes in through `POST /api/data/import` with `kind: "series"`. It comes back through
  `GET /api/data/<name>/rows`, the route a widget's `lse.mydata.rows(name)` uses.
- The table must be wide and numeric: one row per day, one numeric column per symbol. Column
  names come back in lower case. A second import of the same name replaces the table.
- A table with one row per symbol, or with a text column, is accepted but loses rows and columns
  without an error. Our writer must read the table back and compare the row and column counts.
- A board is stored with `PUT /api/workspace/dashboards`. A widget with `lse.mydata.rows` and
  `ui.table` draws an imported table.
- The address `/?view=workspace/sub-ws-dash` opens the dashboard on a fresh load.

## Notebook pages

- A program can create a page (`POST /api/notebooks`) and write text blocks to it
  (`PUT /api/notebooks/<id>`). An image must go through the asset route first.

## Vendor calls

- `/api/update/status` asks the vendor's release feed. There is no switch for it, so the launcher
  answers it locally.
- On the dashboard view the page made no direct request to a vendor host.
