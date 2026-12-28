"""The long check of the edge hunt: whole hunts on made-up markets, where the truth is known.

Run it by hand after a change of `reading.py` or `correct.py`; it takes about half an hour and is
not a part of the check:

    uv run --project alpha python alpha/tests/oracles/hunt_check.py

It writes `alpha/docs/hunt-check.md`; the page of the hunt shows its date and its short sentence.
The hunts are the real ones, with the ledger, the store and both looks. Only the bars are made up.
A corrected number of 10% or less is counted here to measure how often luck gets one. The hunt
itself draws no line.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import hunt
from alpha_terminal.hunt import summary, work
from alpha_terminal.hunt.makers import TOSS
from alpha_terminal.hunt.store import Store

sys.path.insert(0, str(Path(__file__).parent))
from hunt_world import DAYS, STOCKS, money_leads, no_skill, put_in_place, survivors

PAGE = Path(__file__).resolve().parents[2] / "docs" / "hunt-check.md"
COUNTED = 0.10
GAINS = (0.0003, 0.0006, 0.0012)  # a day, for a market with one unit more money traded


def one_hunt(world: object) -> dict:
    """What one whole hunt on this world said."""
    with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        put_in_place(patch, Path(folder) / "state", world, whole=True)
        patch.setenv("ALPHA_DATA_DIR", str(Path(folder) / "data"))
        hunt.start("stocks")
        list(work.steps())
        ideas = Store().ideas()
    listed = summary.ranked(ideas)
    named = listed[listed["corrected"] <= COUNTED]
    planted = listed["name"].str.contains("money traded")
    looked = listed[listed["look_p"].notna()]
    tossed = ideas.loc[ideas["maker"] == TOSS, "look_p"].astype(float)
    best = looked[planted.reindex(looked.index)]
    return {
        "ideas": len(listed),
        "looks": len(looked),
        "named": len(named),
        "named planted": int(planted.reindex(named.index).sum()),
        "first is planted": bool(planted.iloc[0]),
        "best money": float(best["look_low_cost"].iloc[0]) if len(best) else np.nan,
        "tosses": float((tossed < 0.05).mean()),
    }


def many(make: Callable[[int], object], hunts: int, title: str) -> pd.DataFrame:
    found = []
    for seed in range(hunts):
        begun = time.monotonic()
        found.append(one_hunt(make(seed)))
        print(f"{title} {seed + 1}/{hunts}: {time.monotonic() - begun:.0f} s", flush=True)
    return pd.DataFrame(found)


def page(noise: pd.DataFrame, planted: dict[float, pd.DataFrame], alive: pd.DataFrame) -> str:
    today, luck = f"{date.today():%Y-%m-%d}", int((noise["named"] > 0).sum())
    flattered = int((alive["named"] > 0).sum())
    rows = [
        f"| {gain * 100:.2f}% a day | {len(found)} | {found['best money'].mean() * 100:.0f}% | "
        f"{int(found['first is planted'].sum())} | {int((found['named planted'] > 0).sum())} | "
        f"{int((found['named'] - found['named planted']).sum())} |"
        for gain, found in planted.items()
    ]
    return "\n".join(
        [
            "# The long check of the edge hunt",
            "",
            f"Date: {today}.",
            f"In short: on markets without any skill, {luck} of {len(noise)} hunts gave an idea a "
            f"corrected number of 10% or less; on a list of survivors without skill, {flattered} "
            f"of {len(alive)} did.",
            "",
            "Written by `alpha/tests/oracles/hunt_check.py`. Every market here is made up. Run it "
            "again after a change of `reading.py` or `correct.py`.",
            "",
            f"- Each world: {STOCKS} linked stocks, {DAYS} days, fat tails; "
            f"{noise['ideas'].iloc[0]} ideas and 100 coin tosses in each hunt. The two switches on "
            "the VIX are left out, because a made-up market has none.",
            f"- Seeds: 0 to {len(noise) - 1} for the markets without skill, and from 0 on for each "
            "other world.",
            "- 10% is where this page counts. The hunt draws no line.",
            "",
            "## Markets without skill",
            "",
            f"- Hunts: {len(noise)}; second looks in a hunt: {noise['looks'].mean():.1f}.",
            f"- Hunts with at least one idea at 10% or less: {luck} ({luck / len(noise):.0%}).",
            "- Theory gives about 10 in 100 such hunts when ideas are read before costs. They are "
            "read after costs, so luck has to beat the costs too, and fewer are named.",
            f"- Ideas at 10% or less, all hunts together: {int(noise['named'].sum())}.",
            f"- Coin tosses that looked better than 1 in 20 luck: {noise['tosses'].mean():.1%} "
            "(5% are expected).",
            "",
            "## A planted edge: more money is traded in a stock before it rises",
            "",
            "| Its size | Hunts | Its second look, a year after costs | It stands first | "
            "It has 10% or less | Other ideas at 10% or less |",
            "|---|---|---|---|---|---|",
            *rows,
            "",
            "## Survivors only, without skill",
            "",
            f"The list is the {STOCKS} of {STOCKS * 5} stocks with the most money traded on the "
            "last day.",
            "",
            f"- Hunts: {len(alive)}; with at least one idea at 10% or less: {flattered}.",
            f"- Ideas at 10% or less, all hunts together: {int(alive['named'].sum())}.",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise", type=int, default=60)
    parser.add_argument("--others", type=int, default=12)
    args = parser.parse_args()
    noise = many(no_skill, args.noise, "without skill")
    planted = {
        gain: many(lambda seed, g=gain: money_leads(seed, gain=g), args.others, f"planted {gain}")
        for gain in GAINS
    }
    alive = many(survivors, args.others, "survivors")
    PAGE.write_text(page(noise, planted, alive), encoding="utf-8")


if __name__ == "__main__":
    main()
