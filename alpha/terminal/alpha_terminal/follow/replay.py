"""One rerun of a followed script, as it would have stood at the close of one day.

A script should close an open trade on the last bar, so on plain bars the newest day would show no
position and its return would change a day later. Each rerun therefore gets one flat bar more, on
the next day the market trades, at the day's own close: the script sees that a next bar exists and
learns nothing from it. A missed day gets its own rerun on the bars up to that day.

Many scripts write a trade only when it ends, and then an open trade cannot be seen here.
`hides_open_trades` finds them when a follow starts, so that no page calls such a day "none".

The rerun is inner work of the engine: no ledger row and no new try, because it chooses nothing.
The engine does not clean the bars of an inner run, so `prepare` is called here.

LSE's history loses its first day every day. The days before its first bar come from the copy that
was kept when the follow began, with prices scaled to today's (a split changes the whole history).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO

import numpy as np
import pandas as pd
from lse_terminal.providers import userdata

from alpha_terminal.engine.clean import prepare
from alpha_terminal.engine.data_flags import data_flags
from alpha_terminal.engine.run_store import load_data
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.state import call
from alpha_terminal.engine.walkforward import returns_of
from alpha_terminal.home.trading_days import next_day_traded
from alpha_terminal.markets.bars import Pacer, fetch_daily_bars, without_closed_days
from alpha_terminal.setup_lab.controls import EVENTS, TRADES
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import day as day_of

PRICES = ["open", "high", "low", "close"]
FOLLOW_AGAIN = "Unfollow the idea, then follow it again."
# Put after the owner's rule text, so that the line numbers of an error are those of the rule. The
# imports are there because a rule from the idea library uses `np` and `pd` without its own.
# `matches` is one of `MATCHES_AS`. The loop waits for the end of the open trade, so as trades it
# can read every true bar. Followed plans hold this text: `separate_matches` keeps name and place.
SETUP_SCRIPT = """{rule}

# From here on: one trade for each match, written by the follow journal of ALPHA Terminal.
import numpy as np
import pandas as pd
from alpha_terminal.setup_lab.controls import separate_matches as _separate_matches
from alpha_terminal.setup_lab.study import answers as _answers

trades, _free_from = [], 0
_true_bars = [int(_p) for _p in np.flatnonzero(_answers(df, rule)) if _p >= {warmup}]
for _match in {matches}:
    if _match < _free_from or _match + 1 >= len(df):
        continue
    _free_from = _match + {hold}
    _left = min(_free_from, len(df) - 1)
    trades.append(
        {{"entry_i": _match + 1, "exit_i": _left, "exit": float(df["close"].iloc[_left])}}
    )
"""


MATCHES_AS = {EVENTS: "_separate_matches(_true_bars)", TRADES: "_true_bars"}


class FollowError(RuntimeError):
    """An idea cannot be followed or read again; the message is a plain sentence."""


@dataclass(frozen=True)
class Seen:
    """What the idea did on one day."""

    position: str  # after the close: long, short, none, or "12 names"
    ret: float  # the return of the day, after costs
    names: tuple[str, ...] = ()  # of an idea that holds many markets

    @classmethod
    def of_names(cls, names: tuple[str, ...], ret: float) -> Seen:
        count = f"{len(names)} name{'' if len(names) == 1 else 's'}"
        return cls(count if names else "none", ret, names)

    def as_json(self) -> dict:
        names = {"names": list(self.names)} if self.names else {}
        return {"position": self.position, "return": self.ret, **names}


@dataclass(frozen=True)
class Replay:
    days: dict[str, Seen]  # each day after the start, oldest first
    result: dict  # the engine's stored result of this rerun, the added bar included
    bars: pd.DataFrame  # the bars the script saw, the added one last
    made: float  # the net profit of this rerun, in money


def data_files() -> dict[str, str]:
    """The owner's My Data files under both names a script may use, as their test route gives them.

    Their function for it lives inside their route and cannot be called from here.
    """
    files: dict[str, str] = {}
    for name in userdata.load_manifest():
        path = userdata.dataset_path(name)
        if path is not None and path.exists():
            files[name] = str(path)
            files.setdefault(userdata._slug(name).lower(), str(path))
    return files


def read_bars(api: TerminalApi, symbol: str, pacer: Pacer) -> pd.DataFrame:
    """The daily bars as LSE sends them, in the shape a test runs on; not cleaned yet."""
    raw = fetch_daily_bars(api, symbol, pacer)
    if raw.empty:
        raise FollowError(f"LSE sent no daily bars for {symbol}.")
    bars = raw.reset_index(drop=True)
    bars.insert(0, "ts", pd.DatetimeIndex(raw.index).as_unit("s").asi8)
    return bars


def cleaned(plan: Mapping, raw: pd.DataFrame) -> pd.DataFrame:
    """The completed bars. For use inside an engine call, as `prepare` is."""
    bars = prepare(raw, plan["symbol"], plan["script"])
    # `prepare` keeps the bars of closed days when the terminal cannot say the class today, and such
    # a bar would then be written down as a day.
    bars = without_closed_days(bars, plan["asset_class"])
    if bars.empty:
        raise FollowError(f"LSE sent no completed daily bar for {plan['symbol']}.")
    return bars.reset_index(drop=True)


def kept_bars(sha: str) -> pd.DataFrame:
    """The bars a run or a follow stored, with every digit they had."""
    return pd.read_csv(BytesIO(load_data(sha)), float_precision="round_trip")


def with_kept(bars: pd.DataFrame, kept: pd.DataFrame, advice: str) -> pd.DataFrame:
    """The bars with the kept days before their first one, brought to the scale of the bars.

    `advice` ends the sentence of the error: what helps is not the same for a follow and a run.
    """
    older = kept[kept["ts"] < bars["ts"].iloc[0]].copy()
    if older.empty:
        return bars
    shared = kept[kept["ts"].isin(bars["ts"])]
    if shared.empty:
        raise FollowError(
            "The stored bars and LSE's bars of today share no day, so the older prices cannot be "
            f"brought to today's scale. {advice}"
        )
    now = bars.loc[bars["ts"] == shared["ts"].iloc[0], "close"].iloc[0]
    older[PRICES] *= now / shared["close"].iloc[0]
    return pd.concat([older, bars], ignore_index=True)


def with_flat_bar(bars: pd.DataFrame, asset_class: str | None, symbol: str) -> pd.DataFrame:
    """The bars with one more, at the last close, on the next day the market trades."""
    last = bars.iloc[-1]
    after = next_day_traded(pd.Timestamp(int(last["ts"]), unit="s"), asset_class, symbol)
    flat = {"ts": int(after.timestamp()), **dict.fromkeys(PRICES, last["close"]), "volume": 0.0}
    return pd.concat([bars, pd.DataFrame([flat])], ignore_index=True)


def _position(trades: list, ts: int) -> str:
    held = sum(
        trade.qty * (1 if trade.direction == "long" else -1)
        for trade in trades
        if trade.entry_ts <= ts < trade.exit_ts
    )
    return "long" if held > 0 else "short" if held < 0 else "none"


def replay(
    plan: Mapping, raw: pd.DataFrame, files: dict[str, str], upto: str | None = None
) -> Replay:
    """Run the stored script on every bar up to the day `upto`, or up to the newest day."""
    with call("follow") as state:
        bars = cleaned(plan, raw)
        if plan["bars_sha256"]:
            # The copy of an older follow can still hold bars of closed days.
            kept = without_closed_days(kept_bars(plan["bars_sha256"]), plan["asset_class"])
            bars = with_kept(bars, kept, FOLLOW_AGAIN)
        if upto is not None:
            bars = bars[bars["ts"] <= pd.Timestamp(upto).timestamp()]
        frame = with_flat_bar(bars, plan["asset_class"], plan["symbol"])
        got = AlphaEngine().run(
            plan["script"], frame, plan["symbol"], "1d", dict(plan["options"]), files
        )
        result = state.stored_result or {}
        seen = frame if state.fed_candles is None else state.fed_candles
    stamps = [int(ts) for ts, _ in got.equity_curve]
    returns = returns_of(np.array([equity for _, equity in got.equity_curve], dtype="float64"))
    by_day = dict(zip(stamps[1:], returns.tolist(), strict=True))
    days = [int(ts) for ts in bars["ts"] if day_of(ts) > plan["start"]]
    if any(ts not in by_day for ts in days):
        raise FollowError("The script took bars out of its data, so its days cannot be read.")
    by_name = {day_of(ts): Seen(_position(got.trades, ts), by_day[ts]) for ts in days}
    return Replay(by_name, result, seen.reset_index(drop=True), got.net_profit)


def faults_since(start: str, again: Replay) -> list[str]:
    """The price jumps and the gaps in the bars of a rerun from the day `start` on, in sentences.

    A move into a day before the start is not in the paper return, so it is not named.
    """
    bars = again.bars.iloc[:-1]  # the last one was added
    trades = [(t["entry_ts"], t["exit_ts"]) for t in again.result.get("trades", ())]
    return data_flags(bars[bars["ts"] >= pd.Timestamp(start).timestamp()], trades)[1]


def hides_open_trades(plan: Mapping, raw: pd.DataFrame, files: dict[str, str]) -> bool | None:
    """Whether the script leaves out a trade that is still open; None without a trade to check.

    The newest trade held for 2 bars or more is looked at again on the bars up to its entry: a
    script that closes an open trade on the last bar has a position there.
    """
    whole = replay(plan, raw, files)
    trades = [trade for trade in whole.result["trades"] if trade["bars_held"] >= 2]
    if not trades:
        return None
    # The first bar the script saw has no return, so a trade entered there is read one bar later.
    first, second = (int(ts) for ts in whole.bars["ts"].iloc[:2])
    day = day_of(max(second, *(trade["entry_ts"] for trade in trades)))
    then = replay({**plan, "start": day_of(first)}, raw, files, day)
    return then.days[day].position == "none"
