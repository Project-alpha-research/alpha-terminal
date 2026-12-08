"""Their tested-run record, written by our engine so their "To strategy IDE" stamp works.

Their stamp reads `tested_runs.json` in their config folder and, for a script with no `# run:`
line, adds the line of the first record with the same code hash. Their code only reads that file
and nothing of theirs writes it, so ours writes it in their shape. The newest run goes first
because their stamp takes the first match. The file is replaced whole through a temporary file in
the same folder, so their reader never sees half a file. Two runs at the same moment may each
miss the other's record: the stamp then points at the older run, which is still a run that tested
the script.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

from lse_terminal.engine.config import config_dir

KEEP = 500


def tested_runs_path() -> Path:
    return config_dir() / "ai-workspace" / "tested_runs.json"


def _read(path: Path) -> list:
    try:
        found = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    return found if isinstance(found, list) else []


def record_tested_run(
    script_hash: str, symbol: str, timeframe: str | None, trades: int, net_profit: float
) -> None:
    """Put this run first in the file; raises OSError when the file cannot be written."""
    path = tested_runs_path()
    first = {
        "hash": script_hash,
        "symbol": symbol,
        "timeframe": timeframe,
        "trades": trades,
        "net_profit": net_profit,
        "ts": int(time.time()),
    }
    kept = [first, *_read(path)][:KEEP]
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tested-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(kept, fh)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
