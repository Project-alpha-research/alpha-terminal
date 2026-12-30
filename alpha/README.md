# ALPHA Terminal: our additions

This repository is LSE Terminal (MIT, by London Strategic Edge) plus our additions. Their code is
everything outside this folder, and it stays as upstream wrote it. Our code is this folder.

| Path | What it holds |
|---|---|
| `pyproject.toml`, `uv.lock` | Our environment: their terminal (installed in place) plus our packages. Python 3.12. |
| `terminal/alpha_terminal/` | The glue package: launcher, plug-ins, daily jobs, our routes. |
| `terminal/alpha_terminal/text.py` | Days, tables, cut lines and `fit`: use it for every text a call prints, so that it stays under 3,000 characters. |
| `packages/` | Parts carried from Project-ALPHA. A part that a package does as well is replaced by a call of that package. The tests are in `tests/oracles` and `tests/patterns`. |
| `widgets/` | The Home board and its dashboard widgets. |
| `workers/` | Heavy engines in their own environments: `workers/lab/` holds the models, `workers/rdagent/` is RD-Agent ([README](workers/rdagent/README.md)). |
| `tests/` | Our tests: unit tests, oracles, look-ahead guards. |
| `scripts/gate.py` | The one check. |
| `UPSTREAM_BASE` | The commit of their last merged release. |
| `upstream.patch` | The exact difference we allow in their files. Empty means none. |
| `upstream-baseline/` | How their own test suite behaved at their last merged release; the check compares with it. |
| `docs/` | What is left out and why, the measured facts, and the long check of the edge hunt. |

## Commands

`--help` after a command of `alpha-terminal` shows its options.

```sh
uv sync --project alpha                                              # make the environment
uv run --project alpha python alpha/scripts/gate.py check            # ruff, our tests, the upstream guard
uv run --project alpha python alpha/scripts/gate.py upstream         # the upstream guard alone
uv run --project alpha lset --no-browser                             # start their terminal from this checkout
uv run --project alpha alpha-terminal --no-browser                   # start the terminal with our defaults
uv run --project alpha alpha-terminal seed-home                      # put the Home board on the running terminal
uv run --project alpha alpha-terminal seed-rules                     # put ALPHA's research rules into USER.md; your own text stays
uv run --project alpha alpha-terminal seed-library                   # write the published ideas as pages in the workspace folder alpha-library
uv run --project alpha alpha-terminal add-shelf FOLDER               # put your private pages on your own shelf
uv run --project alpha alpha-terminal check-shelf                    # look for sentences of your shelf in the files git tracks here
uv run --project alpha alpha-terminal scan                           # read the markets; write the Home tables, the day's page and the report pages
uv run --project alpha alpha-terminal runs-table                     # write the Research runs table for Home
uv run --project alpha alpha-terminal report                         # write one Notebook page per tested idea
uv run --project alpha alpha-terminal hunt-step                      # do one step, up to 10 minutes, of the edge hunt that was started
uv sync --frozen --project alpha/workers/lab                         # make the lab (several GB); again after each update of it
uv sync --project alpha/workers/rdagent                              # make the environment of RD-Agent (about 0.7 GB)
uv run --project alpha python -m alpha_terminal.exam prepare FOLDER  # an exam for the assistant with planted faults; it prints what to do
uv run --project alpha python -m alpha_terminal.exam real NAME       # what the records hold on one idea, from test to paper
```

Give the exam after a change of the rules or of the model. For `real`, set `LSE_TERMINAL_CONFIG_DIR` as
the terminal in use has it.

## The ALPHA panel

The ALPHA button in the terminal's top bar lists everything ALPHA can do. Each tool is one small file
in `terminal/alpha_terminal/tools/`, named after its id: a change that adds something the owner can
use adds its file there. Two environment variables, read by the terminal, feed the System part of the panel:

| Variable | What it names |
|---|---|
| `ALPHA_SYSTEM_STATUS` | The JSON file with the state of the jobs, the last scan, the last backup and the disk. Its `jobs.hunt` is `running` or `waiting` when something outside starts `hunt-step` again and again; the texts of the hunt read it. |
| `ALPHA_OPS` | The program that "Scan now" and "Back up now" start, with the one argument `scan` or `backup`. An exit code other than 0 means that the job failed; the panel then says so. What it prints goes to `system-scan.txt` or `system-backup.txt` in the terminal's state folder, new at each start, and the panel shows the last three lines. |

Without them the panel says that the system part is not set up here.

The System part also has a field for the name and email address that the SEC asks of every program.
They stay in one file of the terminal's state folder, readable for this user alone, and
the panel shows only whether they are set.

## How their releases arrive

`git remote add upstream https://github.com/londonstrategicedge/lse-terminal.git`, then a merge
commit of their release (never a squash). The merge updates `UPSTREAM_BASE`, and `upstream.patch`
when we hold a marked line in one of their files. The guard then proves that each of their files
equals their release, except the patch file.
