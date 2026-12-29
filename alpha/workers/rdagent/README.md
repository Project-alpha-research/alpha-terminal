# RD-Agent worker

RD-Agent (Microsoft, `rdagent==1.0.0`) looks for cross-market factors on a theme by itself. Its own
factor loop runs unchanged: it proposes, writes code, repairs it, reads the result and proposes
again. ALPHA adds the data, the judge (`research/panel_test.py`), the budget and the restart.

```sh
uv sync --project alpha/workers/rdagent     # once: Python 3.11, about 0.7 GB
```

The assistant uses it through `run_python`:

```python
from alpha_terminal.research import agent

print(agent.start("calm stocks that recover after a sharp fall"))  # up to 10 runs in a row
# or, on all coins, those that left too:
# agent.start("coins that calm down after a crash", asset_class="crypto-wide", horizon=7)
# or with a paper for the first round; the first call only asks for a yes to that file:
# agent.start("momentum over a year", paper="~/Downloads/paper.pdf")
print(agent.status())
print(agent.best())  # the best few, beside what luck alone gives
print(agent.stop())
```

`<state folder>/research-agent/route.json` names the model, its two prices and the key file. The
key file is a `NAME=value` file with `ALPHA_GATEWAY_API_KEY` and `ALPHA_GATEWAY_API_BASE`, both of
OpenRouter: the caps count the cost that OpenRouter reports with each reply. The two prices are the
highest that may be paid; OpenRouter is told to use no dearer provider. Embeddings are local (Ollama,
`nomic-embed-text`).

| File | What it is |
|---|---|
| `worker.py` | Starts RD-Agent's loop, or goes on from its last checkpoint. |
| `instruction.py` | The words the loop starts with: the theme, then the job's `handover.txt`. |
| `loop.py` | The loop with whole checkpoints; the model client that ends the process at a cap. |
| `paper.py` | The loop for a job with a paper: RD-Agent's report reader makes the first round from `paper.txt`. |
| `plugins.py` | The four classes RD-Agent loads: scenario, coder, runner, feedback. |
| `market_words.py` | What RD-Agent is told about who is in the panel: survivors, or also the coins that left. |
| `factor_data.py` | `daily_pv.h5` for the factor code, and the look-ahead check (a flag). |
| `sandbox.py`, `factor.sb` | Runs factor code as one process with no network, no key and no other file (macOS). |
| `serve_gateway.py`, `gateway/` | The one process with the key: 60 calls and 10 USD a run, 50 USD a month. `gateway/` is carried from Project-ALPHA byte for byte. |
| `parent.py` | Ends a process when the one that started it is gone. |

The other half is in `alpha/terminal/alpha_terminal/research/`: `agent.py` (start, status, stop),
`agent_best.py`, `agent_handover.py` (what a new job is told first; the owner's own notes only with
`lessons=True`, after his yes), `agent_parts.py` (which parts of RD-Agent are used),
`agent_paper.py` (the text of a paper; it leaves the Mac only after a yes for that file),
`agent_supervisor.py`, `agent_judge.py`, `agent_markets.py`, `agent_report.py`, `agent_files.py`.

## Facts to keep

- A run is only a budget. RD-Agent's history goes from one run into the next whole, because the
  loop is restored from its own checkpoint. ALPHA shortens nothing.
- After a kill, finished steps are not repeated. A step that was cut off is repeated, and replies
  that were already paid for come from RD-Agent's own chat cache. A call that was under way is lost.
- Factor code never runs in the worker's process. Its `result.h5` is turned into parquet inside the
  sandbox, because an HDF file can carry a pickle that runs code when it is read.
- The caps count real charges. Before each call the most it can cost is held back, and one call is
  paid at a time over all gateways, so calls cannot pass a cap together. If a call still costs more
  than was held back (a price in `route.json` that is too low), it is the last one: the job stops
  and says so. A reply that does not report its cost stops the job too.
- Look-ahead is a flag. Code that gives other numbers on each run is compared with itself: a change
  far above its own noise is flagged, a smaller one is reported as "could not be ruled out".
- Factor code is one process and cannot start another. A guard ends it at the time limit and when
  the worker is gone.
- `exclude-dependencies` in `pyproject.toml` leaves out what the factor loop does not import.
  After an RD-Agent update, run a rehearsal with a fake model server before a paid run.
