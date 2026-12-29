"""Put the chart template "ALPHA Classic" in the terminal's list of templates, once.

To use it: open "Templates" above the chart, or right-click the chart and take "Chart template",
then choose ALPHA Classic. It gives candles, the 50-bar and the 200-bar average, and volume with
its average.

Why it is built this way: their chart keeps its templates as rows of one stored list, so a ready
template is one more row, written with their own route. The list belongs to the owner. So the row is
added a single time and the record of that is what counts, not the row: when the owner deletes or
changes it, nothing comes back. The read and the write name one window, so the store merges our row
with a template that was saved in between (see `home/seed.py`).

The row names no market, no timeframe and no colours: their page then leaves those as they are.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from alpha_terminal.home.board import board_hash
from alpha_terminal.home.seed import read_record, write_record
from alpha_terminal.paths import state_dir
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

TEMPLATE_ID = "alpha-classic"
TEMPLATE_NAME = "ALPHA Classic"
RECORD_FILE = "layout-seed.json"
SEED_WINDOW = "alpha-seed-layout"
LAYOUT_DATA = {
    "shell": {
        "chart_type": "candles",
        "indicators": [
            {"name": "sma", "params": {"length": 50}},
            {"name": "sma", "params": {"length": 200}},
            {"name": "volume_sma", "params": {}},
        ],
    }
}
_PATH = "/api/workspace/layouts"


def seed_layout(api: TerminalApi, state: Path | None = None) -> list[str]:
    """Add the template when it was never added; a problem is one line and stops nothing."""
    record = (state if state is not None else state_dir()) / RECORD_FILE
    if read_record(record):
        return []
    try:
        rows = api.get(_PATH, window=SEED_WINDOW)["value"]
        # The store gives `null` until something was saved there.
        rows = [] if rows is None else rows
        if not isinstance(rows, list):
            return [f"Chart template {TEMPLATE_NAME}: not added, the stored list is damaged."]
        # The record can be lost while the row is there; a second one would stand beside it.
        if not any(isinstance(row, dict) and row.get("id") == TEMPLATE_ID for row in rows):
            api.put(_PATH, [*rows, _row()], window=SEED_WINDOW)
    except TerminalApiError as error:
        return [f"Chart template {TEMPLATE_NAME}: not added. {error}"]
    write_record(record, {"layout_hash": board_hash(LAYOUT_DATA)})
    return []


def _row() -> dict:
    now = dt.datetime.now(dt.UTC).isoformat()
    return {
        "id": TEMPLATE_ID,
        "name": TEMPLATE_NAME,
        "created_at": now,
        "updated_at": now,
        "layout_data": LAYOUT_DATA,
    }
