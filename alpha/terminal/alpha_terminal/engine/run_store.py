"""The script and the per-bar result of a run, kept under the hash of their bytes.

A ledger row holds the readings and the hashes, but a report cannot draw an equity line from a
hash, and a check cannot read trades from one. So each outside call also keeps the script as given
and the result it measured, content-addressed in the state folder like the data copies: the same
bytes are stored once, a reader checks the hash before it trusts the file, and nothing is deleted
(a prune needs the owner's yes). The gzip header has no time, so the same result gives the same
bytes on every machine.
"""

from __future__ import annotations

import gzip
import json
import zlib
from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path

import numpy as np
from lse_terminal.backtest.contract import Trade

from alpha_terminal.engine.stats import until_gone
from alpha_terminal.files import put_by_hash
from alpha_terminal.paths import state_dir

RESULT_SCHEMA = "AlphaResultV1"


class RunStoreError(RuntimeError):
    pass


def _put(folder: str, suffix: str, raw: bytes, payload: bytes) -> str:
    sha = sha256(raw).hexdigest()
    put_by_hash(state_dir() / folder / f"{sha}{suffix}", raw, payload)
    return sha


def store_script(text: str) -> str:
    raw = text.encode("utf-8")
    return _put("scripts", ".py", raw, raw)


def _result_bytes(payload: Mapping) -> bytes:
    return json.dumps(
        {"schema": RESULT_SCHEMA, **payload},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def result_hash(payload: Mapping) -> str:
    """The hash `store_result` gives this result, without a write."""
    return sha256(_result_bytes(payload)).hexdigest()


def store_result(payload: Mapping) -> str:
    raw = _result_bytes(payload)
    return _put("results", ".json.gz", raw, gzip.compress(raw, mtime=0))


def _damaged(what: str, sha: str) -> RunStoreError:
    return RunStoreError(
        f"The stored {what} {sha[:12]} is damaged or missing. "
        "It cannot be used; run the test again to store a new copy."
    )


def _read(what: str, sha: str, path: Path, packed: bool) -> bytes:
    try:
        raw = path.read_bytes()
        raw = gzip.decompress(raw) if packed else raw
    except (OSError, EOFError, zlib.error, ValueError):
        raise _damaged(what, sha) from None
    if sha256(raw).hexdigest() != sha:
        raise _damaged(what, sha)
    return raw


def load_script(sha: str) -> str:
    raw = _read("script", sha, state_dir() / "scripts" / f"{sha}.py", packed=False)
    try:
        return raw.decode("utf-8")
    except ValueError:
        raise _damaged("script", sha) from None


def load_result(sha: str) -> dict:
    raw = _read("result", sha, state_dir() / "results" / f"{sha}.json.gz", packed=True)
    try:
        return json.loads(raw)
    except ValueError:
        raise _damaged("result", sha) from None


def data_path(sha: str) -> Path:
    return state_dir() / "data" / f"{sha}.csv.gz"


def load_data(sha: str) -> bytes:
    """The CSV bytes of a data copy `datastore.store_frame` kept."""
    return _read("data", sha, data_path(sha), packed=True)


def _finite(value: float | None) -> float | None:
    return float(value) if value is not None and np.isfinite(value) else None


def result_payload(
    ts: Sequence[float],
    equity: Sequence[float],
    trades: Sequence[Trade],
    capital: float,
    bars_per_year: float | None,
) -> dict:
    """The result as the file holds it: the return into each bar after the first, and the trades."""
    eq = until_gone(np.asarray(equity, dtype="float64"))  # `honest_stats` has noted a cut
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.array([])
    keep = np.isfinite(returns)
    times = np.asarray(ts, dtype="float64")[1 : len(returns) + 1][keep]
    return {
        "ts": [int(t) for t in times],
        "returns": [float(r) for r in returns[keep]],
        "trades": [
            {
                "entry_ts": t.entry_ts,
                "exit_ts": t.exit_ts,
                "direction": t.direction,
                "pnl": _finite(t.pnl),
                "pnl_pct": _finite(t.pnl_pct),
                "bars_held": t.bars_held,
                "entry_price": _finite(t.entry_price),
                "exit_price": _finite(t.exit_price),
                "qty": _finite(t.qty),
                # The stop the script planned (`engine/stops.py`); None when it gave none.
                "stop": _finite(getattr(t, "_stop", None)),
            }
            for t in trades
        ],
        "capital": _finite(capital),
        "bars_per_year": _finite(bars_per_year),
    }
