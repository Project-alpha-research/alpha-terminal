# Their test suite: the recorded baseline

Upstream ships its own tests in `tests/` (Python and Node), but no CI. This folder records how their
suite behaved on Linux at the upstream base. The CI job `theirs` runs their suite again and compares
it with this record.

## The rule

- A test listed in `known-failures.txt` may fail. CI does not run it.
- Any other failure is a regression. The job `theirs` fails, and so does `ci-ok`.
- Never add a test to `known-failures.txt` to make CI pass. Add a test only when it fails in a clean
  run of the upstream base, and write the reason on the comment line above it.
- When a new upstream release arrives, measure again and replace this record in the same change.

## When the job runs

- On a pull request or a merge group that changes a file outside `alpha/`, `.github/` and
  `CLAUDE.md`, or that changes `alpha/UPSTREAM_BASE`, `alpha/upstream.patch` or this folder.
- Once a week, and by hand (`workflow_dispatch`). Their dependencies are not locked, so a new
  release of one of their libraries can change the result even when nobody changes their files.
- In all other cases the job ends at once with success, and its log says why.

## How it was measured

- Date: 2026-12-07. Upstream commit: `1aa095ded0e497aa68ce771d6a4ff6705c4e0fe3` (see
  `alpha/UPSTREAM_BASE`).
- Linux, Python 3.12.3, Node v22.22.2, npm 11.12.1.
- A new virtual environment with their package only, none of ours:
  `pip install -e ".[dev]" pytest-xdist`. Main versions: pytest 9.2.0, pytest-xdist 3.8.0,
  fastapi 0.165.2, pandas 3.1.2, numpy 2.5.5, lse-data 0.14.0.
- `HOME` was a new temporary folder for each run. Their tests never saw a real home folder.

```sh
npm ci --prefix frontend
node tests/gen_ts_truth.mjs                       # writes tests/data/ts_truth.json (ignored by git)
python -m pytest tests/ -q -p no:cacheprovider -n 3
node --test --test-concurrency=2 tests/test_*.mjs tests/test_*.cjs
```

## Results

| Suite | Passed | Failed | Skipped | Wall time |
|---|---|---|---|---|
| Python (`pytest`, 3 workers) | 1539 (and 7 subtests) | 1 | 13 | 41 min 56 s |
| Node (`node --test`) | 246 | 0 | 0 | 14 s |
| `gen_ts_truth.mjs` | 103 indicators written | | | 1.2 s |

- The one failure is in `known-failures.txt`, with its reason.
- 12 skips say "the kit's stand-in is not beside this kit". Their broker tests look for stand-in
  brokers (`tests/fake_*.py`) that their repository does not ship. These tests skip on every
  machine.
- 1 skip was the indicator parity test (`tests/test_indicator_parity.py::test_ts_parity`). The
  Python run had no `tests/data/ts_truth.json`. With the file made first, as CI does, the test runs
  and passes. So in CI expect 1540 passed, 12 skipped and 1 deselected.

## Why the Python suite is slow

The Python run used about 36% of one CPU over 42 minutes on 3 workers. Most of the time is waiting,
not computing:

- Many tests build a full app (`create_app()`) with new, empty config folders. A new app seeds the
  sample data library on first launch: ten CSV files written with pandas and 20 `fsync` calls. That
  takes about 2 to 3 seconds for each such test. About 320 test functions build an app.
- Broker tests start adapter programs as subprocesses and wait for them with fixed sleeps and
  polling deadlines of up to 60 seconds.
- A few single tests take 25 to 40 seconds each.

Their runtime is theirs to change. We do not edit their tests.
