"""The markets a research job may work on, and the coin table as files of the job.

Why it is built this way: a job lasts for days and three programs share it, so what it reads must
not move under it. The coin table is written into the job once, with the state of each coin beside
the prices, and is built again from those files for each factor. The panel test needs those states:
they say which coin left, and a list of today's coins would hold only the ones that lived.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from alpha_terminal.markets.universe import Market
from alpha_terminal.research.agent_files import AgentError, read_json, write_json
from alpha_terminal.research.bars_store import index
from alpha_terminal.research.crypto_wide import Coin, WidePanel
from alpha_terminal.research.panel_coins import count_left
from alpha_terminal.research.panel_report import WIDE, class_sentences

COINS_FILE = "coins.json"


def check_class(asset_class: str) -> None:
    """Refuse a class that nothing here holds, before a job is made for it.

    An empty library knows no class yet; the job then ends with the sentence that says what to run.
    """
    if asset_class == WIDE:  # its files are no part of the library
        return
    held = {row["asset_class"] for row in index() if row.get("asset_class")}
    known = sorted({*held, WIDE})
    if held and asset_class not in known:
        raise AgentError(
            f"There are no markets of the class {asset_class!r}. Use one of: {', '.join(known)}."
        )


def write_coins(job: Path, panel: WidePanel) -> None:
    coins = {
        name: {
            "first": coin.first.isoformat(),
            "last": coin.last.isoformat(),
            "state": coin.state,
            "earlier_names": list(coin.earlier_names),
        }
        for name, coin in panel.coins.items()
    }
    # What the report says of them, counted once here, so it needs no prices later.
    call = {"asset_class": WIDE, "markets": len(coins), "left": count_left(panel)}
    write_json(job / "panel" / COINS_FILE, {"coins": coins, "words": class_sentences(call)})


def coin_words(job: Path) -> list[str]:
    """The panel test's own sentences on the coins of the job; none before the table is written."""
    return read_json(job / "panel" / COINS_FILE, {"words": []})["words"]


def coin_panel_of(job: Path, frames: Mapping[str, pd.DataFrame]) -> WidePanel:
    """The table the job began with."""
    stored = read_json(job / "panel" / COINS_FILE)["coins"]
    coins = {
        name: Coin(
            pd.Timestamp(coin["first"]),
            pd.Timestamp(coin["last"]),
            coin["state"],
            tuple(coin["earlier_names"]),
        )
        for name, coin in stored.items()
    }
    markets = tuple(Market(name, "crypto") for name in frames["close"].columns)
    return WidePanel(**frames, markets=markets, missing=(), short=(), coins=coins)
