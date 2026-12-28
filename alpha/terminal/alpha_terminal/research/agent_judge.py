"""The two steps of the research agent that need ALPHA's own environment: the bars and the test.

RD-Agent lives in another Python, so the two sides meet in files. `freeze` copies the bars library
once, or the table of all coins, so every factor of a job is read on the same days. `judge` gives
each factor's values to `panel_test` and keeps the whole answer. A factor whose answer is on disk
is not read again, so a restart adds no second ledger row for it.

    python -m alpha_terminal.research.agent_judge freeze <job folder>
    python -m alpha_terminal.research.agent_judge judge <job folder> <factor folder> ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from alpha_terminal.local_data import LocalDataError
from alpha_terminal.research.agent_files import AgentError, write_json
from alpha_terminal.research.agent_markets import coin_panel_of, write_coins
from alpha_terminal.research.bars_store import BarsStoreError, ResearchPanel, load_panel
from alpha_terminal.research.crypto_wide import wide_panel
from alpha_terminal.research.panel_report import WIDE

FIELDS = ("open", "high", "low", "close", "volume")
NOT_TOLD_APART = (
    "Look-ahead could not be ruled out: the code gives other numbers each time it runs on the same "
    "data, so on {} of the shortened panels a use of later days cannot be told from that."
)


def freeze(job: Path) -> None:
    """Write the job's bars and what they hold; done once, the finished job file says so."""
    facts = json.loads((job / "job.json").read_text())
    if facts.get("markets"):
        return
    of_coins = facts["asset_class"] == WIDE
    panel = wide_panel() if of_coins else load_panel(asset_class=facts["asset_class"])
    days = panel.close.index
    if not len(days):
        raise AgentError(
            f"The bars library holds no {facts['asset_class']} markets. Run alpha-terminal scan."
        )
    (job / "panel").mkdir(exist_ok=True)
    for name in FIELDS:
        getattr(panel, name).to_parquet(job / "panel" / f"{name}.parquet")
    if of_coins:
        write_coins(job, panel)
    found = {
        "markets": len(panel.close.columns),
        "first": f"{days[0]:%Y-%m-%d}",
        "last": f"{days[-1]:%Y-%m-%d}",
    }
    write_json(job / "job.json", {**facts, **found})


def judge(job: Path, names: list[str]) -> None:
    from alpha_terminal.research.panel_test import PanelTestError, panel_test

    facts = json.loads((job / "job.json").read_text())
    frames = {name: pd.read_parquet(job / "panel" / f"{name}.parquet") for name in FIELDS}
    if facts["asset_class"] == WIDE:
        panel = coin_panel_of(job, frames)
    else:
        panel = ResearchPanel(**frames, markets=(), missing=(), short=())
    for name in names:
        folder = job / "factors" / name
        request = json.loads((folder / "request.json").read_text())
        try:
            answer = panel_test(
                pd.read_parquet(folder / "values.parquet"),
                name=request["name"],
                horizon=facts["horizon"],
                asset_class=facts["asset_class"],
                panel=panel,
                source=(folder / "factor.py").read_text(),
                lookahead=tuple(request["lookahead"]),
            )
            if request.get("unsure"):
                answer["text"] += "\n" + NOT_TOLD_APART.format(request["unsure"])
                answer["lookaheadUnsure"] = request["unsure"]
        except PanelTestError as error:
            answer = {"error": str(error)}
        write_json(folder / "reading.json", {"name": request["name"], **answer})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("freeze", "judge"))
    parser.add_argument("job", type=Path)
    parser.add_argument("factors", nargs="*")
    args = parser.parse_args(argv)
    try:
        if args.step == "freeze":
            freeze(args.job)
        else:
            judge(args.job, args.factors)
    except (AgentError, BarsStoreError, LocalDataError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
